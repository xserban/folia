# Failures at scale

Source: https://xserban.github.io/folia/frontier-systems/posts/f5-failure-at-scale/ · Version 0.22 (2026-12-26) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture builds on 1.4. Lectures 5.2 and 5.3 continue with checkpoints and with recovery.*

## Introduction

A single server in a large cluster is a reliable machine. In the training of Llama 3 405B, there was one interruption for about every nine months of operation of a server with eight GPUs. The run used about 2,000 such servers, and it was interrupted almost eight times a day. This lecture explains how both statements can be true, how the frequency of failures is measured and used, and which faults cause them.

Lecture 0.2 §3 followed a single failure, constructed as an example, through the systems of a stack. Lecture 0.1 §1 introduced the observation that interruptions become more frequent with the size of a job, and Lecture 1.4 §3 calculated how much training time they cost. Both took the frequency as given. Here it is the subject, because three decisions depend on it: how often the state of the training is saved (see Lecture 5.2), how much effort is spent on a fast recovery (see Lecture 5.3), and how many spare servers and days a plan has to include (see Lectures 5.5 and 5.6). An estimate that is wrong by a factor of three affects all of them.

**Running example.** Meta trained Llama 3 405B on up to 16,384 H100 GPUs in 2,048 servers. Its report counts the interruptions of 54 days: 466 in total, of which 47 were planned and 419 unexpected [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…]. It also assigns a cause to each of the 419. This run is the example of the whole of Part 5. Other fleets appear where they show something that this run does not.

**Outline.** The background separates four words: fault, error, failure, and interruption. §1 explains why large jobs are interrupted so often, first with ten servers and then with 2,048. §2 shows how a rate of interruptions is measured, compared, and used. §3 orders the kinds of faults and examines what caused the interruptions in two large runs. §4 follows one kind, an error in GPU memory, from the first wrong bit to the interruption. §5 considers how many servers one fault affects, and faults that slow a job without stopping it. §6 states where an average rate misleads, and §7 how faults are kept away from a job. §8 combines everything in a plan for one job.

**To remember.** At scale, failure is a normal condition of a training job. It can be counted and predicted on average, so it belongs in the plan.

## Background: four words

**In short.** A fault is a defect, an error is a wrong state that it causes, and a failure is the moment when a part stops doing its work. An interruption is a failure of the whole job. Many faults are repaired or corrected before they lead to an interruption.

Reports use the words fault, error, and failure in different ways, and often one for another. Their numbers can only be compared if it is clear which event was counted.

### Faults, errors, failures, and interruptions

Lecture 0.1 §4 called any error that degrades the result of a stage a fault. This lecture uses the word in a narrower sense. A *fault* is a defect or a disturbance, for example a worn contact, a mistake in a program, or a particle that changes the charge of a memory cell. An *error* is the wrong state that results from it, such as a bit that reads 1 and should be 0. A *failure* is the event in which a part or a service stops delivering what it should. When the training job itself stops, this lecture speaks of an *interruption*.

**An example.** A memory cell of a GPU changes its value. This is a fault, and the wrong bit is an error. In most cases the memory corrects the bit when it is read, and nothing further happens. If two bits of the same word are wrong, the memory can detect the error but not correct it. The program that needs the word is terminated, which is a failure of one process. The other processes of the training job wait for it, so the job is interrupted.

At each of these steps the sequence can end without harm. For this reason the number of errors in a cluster is much larger than the number of interruptions, and the first says little about the second.

The word *interruption* includes planned stops, for example for new firmware. In this lecture it means an unplanned one, unless the text says otherwise.

**To remember.** A fault can cause an error, an error can cause a failure, and the failure of a part can interrupt the job. Before you compare two reports, find out which of these events each of them counts.

## 1. Why large jobs are interrupted so often

**In short.** If every part has a small chance of stopping the job, the chances of all parts add up. A thousand servers that each cause one interruption in a thousand days cause one a day together. In the run of Llama 3, there was one interruption for about every six years of operation of a single GPU, and the job of 16,384 GPUs was interrupted every three hours. If the same servers ran many small jobs, a failure of one server would stop only one of them.

Large training jobs are usually *synchronous*: in every step, all GPUs exchange results, and none can continue without the others. According to Meta’s report, “a single GPU failure may require a restart of the entire job” [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…]. The job therefore runs only while all of its GPUs, the servers around them, the network, and the storage work at the same time.

### A calculation with ten servers and with 1,000

Assume a server that interrupts its job once in 1,000 days on average. This is an invented number, and it describes a very reliable machine. Assume also that the servers fail independently of each other, and that the rate does not change with time. All calculations of this section use these two assumptions, and §6 examines where they fail.

With ten such servers, one of them interrupts the job about once in 100 days. A training run of two weeks will probably not be interrupted at all. With 1,000 servers, there is one interruption a day on average. The job stops whichever of them fails.

> **Calculation.** Servers that each interrupt the work once in 1,000 days: 10 servers: 10 ÷ 1,000 = 0.01 a day, or one in 100 days; 1,000 servers: 1,000 ÷ 1,000 = 1 a day

The chance of a day without any interruption follows from the same assumption. One server has a quiet day with a probability of 0.999. All ten have one with 99%. All 1,000 have one with only 37%. An average of one interruption a day therefore does not mean exactly one on every day. About 37% of the days are quiet, equally many have exactly one interruption, and about a quarter have two or more.

> **Calculation.** Chance of a day without any interruption: One server: 999 ÷ 1,000 = 0.999; 10 servers: 0.999 multiplied 10 times by itself = 99%; 1,000 servers: 0.999 multiplied 1,000 times by itself = 37%

More reliable parts alone do not solve the problem. If the servers are improved so that they fail half as often, the job can be twice as large before it is interrupted as often as before. The largest jobs have grown by more than that. Since the 16,000 GPUs of Llama 3, some models have been trained with 100,000 to 200,000 GPUs [Salpekar et al. 2026, Section 1 Introduction], according to a later paper from Meta.

**To remember.** The rates of all parts add up. A job of 1,000 servers is interrupted 1,000 times as often as a job of one server, even if every server is very reliable.

### Llama 3 on 2,048 servers

In the 54 days that Meta reports, the job used 21.2 million GPU-hours, if all 16,384 GPUs ran the whole time, as we assume here. If fewer were in use for a part of the period, the true rate is higher. With 419 interruptions, this gives a *rate* of 20 interruptions for each million GPU-hours. For a single GPU this is one interruption in 5.8 years, and for a server with eight GPUs one in 264 days. The job as a whole was interrupted every 3.1 hours, or 7.8 times a day.

> **Calculation.** Rate of interruptions in the run of Llama 3: GPU-hours: 16,384 × 54 days × 24 h = 21.2 million; 419 ÷ 21.2 million = 20 for each million GPU-hours; One GPU: one interruption in 51,000 hours, or 5.8 years; One server with 8 GPUs: 264 days; The job: 1,296 h ÷ 419 = 3.1 h, or 7.8 a day

This is a rate *per GPU of the job* and not a property of the GPU alone, since a cable or a program may have caused an interruption. It can be applied to a job of any size, provided that the servers, the network, and the software are similar.

The time between interruptions, the *interval*, is one divided by the number of GPUs times the rate. At the same rate, a job on 1,024 GPUs is interrupted about every two days. A job eight times as large as that of Llama 3, on 131,072 GPUs, is interrupted every 23 minutes.

> **Calculation.** The same rate at other sizes: 1,024 GPUs: 49 h, or about 2 days; 16,384 GPUs: 3.1 h; 131,072 GPUs: 23 minutes

Figure 1 shows this relation together with the intervals that were observed in seven cases.

**Figure 1.** Time between interruptions against the size of the job. The interval becomes shorter in proportion to the number of GPUs. At the rate of Llama 3 it is 3.1 hours on 16,384 GPUs. Five of the seven observed jobs lie within the band from 10 to 40 interruptions for each million GPU-hours, and two of Meta’s research jobs have higher rates. *Try:* move the size to 131,072 GPUs, where the interval is 23 minutes at Llama 3’s rate. *Simplified:* the rate of a GPU is the same at every size, and each source counts interruptions in its own way.

The observations support the relation. In two research clusters of Meta, jobs on 8 GPUs ran 47.7 days between failures, and jobs on 1,024 GPUs 7.9 hours [Kokolis et al. 2024, III Understanding Lay of the Land of Large-Scale ML Training Clusters]. The authors conclude that reliability decreases in inverse proportion to the number of GPUs [Kokolis et al. 2024, III Understanding Lay of the Land of Large-Scale ML Training Clusters], most consistently from 32 GPUs on. Two of the seven points, for 8 and for 1,024 GPUs, lie below the band. The jobs on 1,024 GPUs were interrupted at about six times the rate of Llama 3 (§2).

For Llama 3’s job, the chance of an hour without an interruption is 72%, and the chance of a whole day without one is 0.04%. These values assume independent interruptions at a constant rate. If interruptions occur in bursts (§6), quiet periods are more frequent, but they still cannot be predicted. Work that needs an uninterrupted day therefore cannot be planned.

> **Calculation.** Chance of a quiet hour and of a quiet day: Expected in one hour: 1 ÷ 3.09 = 0.32; chance of none: e^(−0.32) = 72%; Expected in one day: 7.76; chance of none: e^(−7.76) = 0.04%, or one day in about 2,300

**To remember.** The time between interruptions is one divided by the number of GPUs times the rate per GPU. At 20 interruptions for each million GPU-hours, it is 50,000 hours divided by the number of GPUs.

The formulas, and the chance of a quiet period

The calculations of this section rest on one model, in which every GPU interrupts the job independently and at a constant rate.

Let $G$ be the number of GPUs and $\lambda$ the rate of one GPU, in interruptions per hour. The rates add up to $G\lambda$, and the mean time between interruptions is

$$
T_{\mathrm{int}} = \frac{1}{G\lambda} .
$$

In a period of length $T$, the expected number of interruptions is $m = G\lambda T$. The actual number varies around it. With independent events at a constant rate, called a Poisson process, the probability of exactly $k$ interruptions is

$$
P(k) = \frac{m^k}{k!}\, e^{-m} .
$$

For $k = 0$ this is $e^{-m}$, the chance of a quiet period. It falls exponentially with the size of the job, whereas the number of interruptions grows only in proportion to it.

The gaps between interruptions follow an exponential distribution, which has two properties that surprise at first. Short gaps are frequent: at a mean of 3.1 hours, about 15% of the gaps are shorter than half an hour, and about 14% are longer than twice the mean. And the past does not matter: after five hours without an interruption, the next one is still 3.1 hours away on average.

**To remember.** At a constant rate, interruptions arrive irregularly. A quick sequence of two or three is not by itself a sign of a new problem.

### Many small jobs or a single large one

The size of the job also determines what one failure costs. Consider the same 2,048 servers with 2,048 independent jobs, each on one server. Assume that the total number of interruptions remains 7.8 a day. This is a simplification, because some faults of the network or the program occur only in a large job. Each interruption now stops only the eight GPUs of one job, and all others continue.

The work that is lost can be compared. Assume that every interruption costs 12.5 minutes, 5 for the restart and 7.5 for the steps that have to be repeated, as in the example of Lecture 1.4 §3. The small jobs together then lose 13 GPU-hours on a day. The single large job loses about 26,000, because all 16,384 GPUs wait and repeat their work each time. This is 7% of the day.

> **Calculation.** Work lost on one day, 12.5 minutes for each interruption: 2,048 jobs: 7.8 × 12.5 minutes × 8 GPUs = 13 GPU-hours; A single job: 7.8 × 12.5 minutes × 16,384 GPUs = about 26,000 GPU-hours; All GPU-hours of the day: 16,384 × 24 = 393,216, of which this is 7%

The two effects multiply, if every interruption still costs the same time and the loss is small compared with the duration of the run. A job of twice the size is interrupted twice as often, and each interruption stops twice as many GPUs. It loses four times as many GPU-hours. The study of Meta’s research clusters describes the same effect as costs that grow with the square of the job size [Kokolis et al. 2024, III Understanding Lay of the Land of Large-Scale ML Training Clusters].

> **Calculation.** A job of twice the size: Interruptions a day: 2 times as many; GPUs stopped by each: 2 times as many; GPU-hours lost: 2 × 2 = 4 times as many, out of 2 times as many

For a job on thousands of GPUs, interruptions must therefore be handled without waiting for a person. Meta reports that of the 419 interruptions, only three required significant manual intervention [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…].

The loss can be reduced in two ways. Interruptions can be made rarer (§7), or each of them can be made less expensive by a faster restart, by less repeated work, or by stopping only a part of the job. Lectures 5.2 and 5.3 treat the second way.

**To remember.** If the time lost for each interruption remains the same, the lost work grows with the square of the job size, because a larger job is interrupted more often and each interruption stops more GPUs. A faster restart reduces the loss at every size.

## 2. Measuring and using a failure rate

**In short.** A rate of interruptions is a count divided by the GPU-hours in which it was collected. It is meaningful only together with what was counted. A count is also uncertain. If interruptions are independent and their rate is constant, the 95% range around a count of 23 extends about 40% upwards and downwards, and around a count of 419 about 10%. The published rates compared here lie between about 10 and 40 interruptions for each million GPU-hours, but some clusters have had much higher ones. A single bad day says little about a change of the rate, whereas a week says more.

To measure its own rate, a team needs a clear definition of the event, a common unit, and an estimate of the uncertainty.

### What is counted

One technical report shows how far apart the counts for a single cluster can be. Kang and co-authors analysed the training of a language model on a cluster with 504 GPUs of the type B200, over about two months (Kang et al. 2026a). The report contains 23 training runs that ended abnormally [Kang et al. 2026a, Section 4.2 Checkpoint Save and Recovery: Storage Bottleneck Analysis, ‘Measured lost tim…], 17 failure events [Kang et al. 2026a, Section 2.2 Failure Characteristics of Large-Scale Clusters], and 21 failures of single servers in 14 periods of downtime [Kang et al. 2026a, Section 4.1 Failure Detection and Precursor Analysis]. None of these numbers is wrong. The first counts how often the training program stopped, and may include stops by the operators. The others count problems in the cluster, each by its own rule.

Four questions make a count usable.

- **Which event?** Errors of a GPU, failures of a server, or interruptions of a job. A plan for a training run needs the last.
- **Which causes?** Only hardware, or also software and stops by the operators.
- **Which jobs?** Only large ones, or also short test runs, which often fail because of mistakes in the program.
- **Which period?** Months after the installation, or its first weeks (§6).

The average time between two events has several names in reports, of which MTBF (mean time between failures) is the most common. The name does not state what was counted, so the four questions have to be answered from the text.

**To remember.** State with every rate which event was counted, for which causes, in which jobs, and over which period.

### From a log to a rate

The number of events is divided by the GPU-hours in which they could have occurred. The training jobs of Kang and co-authors used 60 servers with 8 GPUs each, or 480 GPUs. The report gives 1,294 hours of training and 23 abnormal terminations [Kang et al. 2026a, Section 4.2 Checkpoint Save and Recovery: Storage Bottleneck Analysis, ‘Interval optimiza…].

This is about 621,000 GPU-hours, if all of the runs used the 480 GPUs. The rate is 37 terminations for each million GPU-hours, and the job was stopped every 56 hours on average. The rate is almost twice that of Llama 3, although the job itself was interrupted much less often. The definitions differ, however: the 23 may include stops by the operators, whereas the 419 of Llama 3 exclude planned stops.

> **Calculation.** Rate of the job on 480 GPUs: 1,294 h × 480 GPUs = about 621,000 GPU-hours; 23 ÷ 0.621 million = 37 for each million GPU-hours; Interval: 1,294 h ÷ 23 = 56 h

The interval of 56 hours appears better than the 3.1 hours of Llama 3, but it belongs to a job that is 34 times smaller. With the same rate, a job of 16,384 GPUs would be stopped every 1.6 hours. Only the rate per GPU-hour can be transferred from one size to another.

> **Calculation.** The same rate on 16,384 GPUs: 56 h × 480 ÷ 16,384 = 1.6 h

The hours should be those in which the job was running, because no interruption can occur during a repair. For Llama 3 the difference is small, since the training progressed during more than 90% of the time [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…].

**To remember.** Divide the count by the GPU-hours of the job, and compare jobs by this rate and never by the time between interruptions.

### How certain is it?

Suppose that the same cluster, with unchanged hardware, repeated the training. It would hardly count exactly 23 terminations again. The count could be 19 in one repetition and 28 in another, for example, because the terminations occur at random. One measurement therefore determines the rate only within a range.

If the events are independent and their rate is constant, this range can be approximated by a simple rule: it extends from the measured rate by a share of 2 ÷ √N in both directions, where N is the count. For 23 terminations this is about 42%, and for the 419 interruptions of Llama 3 about 10%. The rule describes a *95% range*. If the measurement were repeated many times and the range calculated each time, about 95% of the ranges would contain the true rate. If interruptions occur in bursts (§6), the assumptions fail, and the true uncertainty is larger.

> **Calculation.** Uncertainty of two counts: 23 terminations: 2 ÷ √23 = 42%; 419 interruptions: 2 ÷ √419 = 10%

By this rule, the rate of the small cluster lies between about 22 and 52 for each million GPU-hours. The exact calculation gives 23 to 56. The two differ because the rule treats the uncertainty as equal in both directions, whereas for small counts it is larger upwards. With a few events the rule should not be used: a count of four corresponds to an exact range from 1.1 to 10.2.

> **Calculation.** Range for the 480 GPUs: By the rule: 37 − 42% = 22, 37 + 42% = 52; Exact, from the Poisson distribution: counts from 14.6 to 34.5 ÷ 0.621 million = 23 to 56

**A comparison of two rates.** The exact range of the small cluster, 23 to 56, does not overlap with that of Llama 3, 18 to 22. At the rate of Llama 3, only 12 terminations would have been expected in the same GPU-hours, and chance alone produces 23 or more in about 0.4% of such cases. Under the assumptions of the calculation, the difference can therefore be regarded as real. What remains open is its reason. The counts have different definitions, and the clusters differ in software, operation, and age, so the comparison does not show that one type of GPU is less reliable than the other.

> **Calculation.** The count of 23 at the rate of Llama 3: 0.621 million GPU-hours × 19.7 = 12 expected; Chance of 23 or more, by the Poisson distribution: 0.4%

The rule also shows how long one has to measure. An uncertainty of 20% requires 100 interruptions, or 5 million GPU-hours at a rate of 20. A job on 16,384 GPUs reaches them in 13 days, and a job on 1,024 GPUs in 203 days. A small cluster therefore cannot determine its own rate within a few weeks and has to plan with a published range.

> **Calculation.** Time until 100 interruptions have been counted, at 20 per million GPU-hours: 100 ÷ 20 × 1 million = 5 million GPU-hours; 1,024 GPUs: 203 days; 16,384 GPUs: 13 days

**To remember.** If interruptions are independent and their rate is constant, a count of N determines the rate to within about 2 ÷ √N, as a 95% range. A hundred interruptions give 20%, and ten give no more than a rough idea. Bursts increase the uncertainty.

### Published rates

The following table lists rates of jobs on hundreds to tens of thousands of GPUs, all converted to the same unit. Every row is the operator’s own report. The box after it gives the source of each row.

> **Calculation.** Rates of other jobs for each million GPU-hours: RSC-1: 6.50 ÷ (1,000 × 8 GPUs × 24 h) = 34; RSC-2: 2.34 ÷ (1,000 × 8 GPUs × 24 h) = 12; Beam: 103 ÷ (6,144 GPUs × 20.2 days × 24 h) = 35; Meta, 32,000 GPUs: 2.3 ÷ (1,000 × 8 GPUs × 24 h) = 12, with 8 GPUs in a server assumed; Prometheus: 1 ÷ 47,000 h = 21, later 1 ÷ 54,000 h = 19

| Jobs                                                           | What was counted                                           | Period                                               |      Rate for each million GPU-hours |
|:---------------------------------------------------------------|:-----------------------------------------------------------|:-----------------------------------------------------|-------------------------------------:|
| Cluster of Kang et al., 480 B200                               | 23 abnormal terminations, possibly with stops by operators | 1,294 hours of training, 480 GPUs assumed throughout |                                   37 |
| Meta, two research clusters with A100, all jobs above 128 GPUs | failures assigned to servers, number not stated            | running time of the jobs in 11 months                |                            34 and 12 |
| Beam, 6,144 GB300                                              | 103 recoveries                                             | 20.2 days, without other uses of the cluster         |                                   35 |
| Llama 3 405B, 16,384 H100                                      | 419 unexpected interruptions, all causes                   | 54 days, all hours, 16,384 GPUs assumed throughout   |                                   20 |
| Meta, a later job on about 32,000 GPUs                         | interruptions, all causes, 678 in the table of causes      | not stated                                           | 12, if a server has 8 GPUs (assumed) |
| Meta, Prometheus, GB200 and GB300, number of GPUs not stated   | faults that start a recovery                               | not stated                                           |                         21, later 19 |

Sources and conversion of the rates

The sources state their results in different units, so each row required its own conversion.

- **Kang et al.** 23 terminations in 1,294 hours on 480 GPUs, as calculated above (Kang et al. 2026a).

- **Meta’s research clusters.** The two rates are 6.50 and 2.34 failures for each 1,000 servers and day [Kokolis et al. 2024, III Understanding Lay of the Land of Large-Scale ML Training Clusters]. Each server has eight GPUs. The count includes failures of servers, and failed jobs for which a health check had reported a serious fault shortly before.

- **Beam.** The report states 103 recoveries in 21.9 days [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’]. In 1.7 of these days the cluster was used for other purposes, so we count 20.2 days. With all 21.9 the rate would be 32 (Team et al. 2026c).

- **Llama 3.** 419 interruptions in 54 days, as calculated in §1 (Grattafiori et al. 2024).

- **Meta, 32,000 GPUs.** The paper states 2.3 interruptions a day for each 1,000 servers [Salpekar et al. 2026, Section 2.2 Hardware Reliability]. We assume eight GPUs in a server.

- **Prometheus.** The average is one interruption in 47,000 GPU-hours, and more than 54,000 after further changes [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc, ¶4].

Meta states as its goal for Prometheus two interruptions a day for 8,000 GPUs [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc, Systematic Reduction of Interruptions], which is a rate of 10, or about half of what it had reached.

> **Calculation.** Meta’s goal: 2 ÷ (8,000 GPUs × 24 h) = 10 for each million GPU-hours

**To remember.** Every rate in the table rests on a count and on an assumption about the GPU-hours. Check both before you use a single row.

All values in the table lie between about 10 and 40, although the jobs differ greatly in size and hardware and were counted by different rules. The table is therefore useful for a first plan, but not for a comparison of GPUs or of companies. Higher rates occur as well. Meta’s research jobs on 1,024 GPUs, with their interval of 7.9 hours, had a rate of 124, about six times that of Llama 3 (see Lecture 1.4 §3). The rows are also a selection, because teams with a very high rate have little reason to publish it.

**To remember.** Without your own data, plan a large job on an established cluster with 20 interruptions for each million GPU-hours, and test the plan with 10 and with 40. Expect more in the first weeks of a cluster or with a new type of machine (§6).

Rates that do not agree within one source

Converting every statement of a source to the same unit is a quick test of its consistency. Four examples show what it can reveal.

**An unclear unit.** A paper on fault tolerance in reinforcement learning states that in pretraining on 100,000 GPUs, failures of machines cause over 3,000 interruptions a week, or 30 for each 1,000 machines [Chen et al. 2025b, Section 2.2 LLM Fault Tolerance System]. With eight GPUs in a server, the first statement gives a rate of 179 for each million GPU-hours, and the second a rate of 22. The two agree only if a machine contains a single GPU. The same paragraph also converts 8.8 failures a week in a cluster of 4,000 GPUs into 2.2 for each 1,000 machines [Chen et al. 2025b, Section 2.2 LLM Fault Tolerance System], so the authors may count every GPU as a machine. The rate would then be 179, far above the table. If a machine is a server with eight GPUs, it is 22, which lies within the range of the table. The paper does not decide between them.

> **Calculation.** Two statements about one cluster: 3,000 a week ÷ (100,000 GPUs × 168 h) = 179 for each million GPU-hours; 30 for each 1,000 servers a week ÷ (8,000 GPUs × 168 h) = 22; 100,000 GPUs are 12,500 servers, and 12.5 × 30 = 375 a week

**A rounded percentage.** Meta reports for Prometheus that interruptions fell by 99% from a peak of nearly 1,000 a day for 8,000 GPUs [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc, Systematic Reduction of Interruptions]. This leaves a rate of 52, but the average intervals in the same article give 21 and 19. This need not be a contradiction. A reduction of 99.6% would lead to 21, and both the 99% and the peak are rounded. The peak may also have included events that are not in the later average. When a percentage is close to 100, the remainder cannot be calculated from it reliably.

> **Calculation.** Reduction in Prometheus: Peak: 1,000 ÷ (8,000 GPUs × 24 h) = 5,208 for each million GPU-hours; 99% less: 52; From the later interval of 54,000 GPU-hours: 19; Reduction that leads to 21: 1 − 21 ÷ 5,208 = 99.6%

**Points and a line.** In the study of Meta’s research clusters, jobs on 1,024 GPUs had a rate of 124, and those on about 4,000 GPUs one of 24. The rate from all jobs above 128 GPUs is 34. The authors note that small jobs were less predictable, because related experiments failed together [Kokolis et al. 2024, III Understanding Lay of the Land of Large-Scale ML Training Clusters]. This remark refers to small jobs, for example on 16 GPUs, and does not explain the difference at 1,024. The authors themselves state that the line agrees well with the observed intervals above 32 GPUs [Kokolis et al. 2024, III Understanding Lay of the Land of Large-Scale ML Training Clusters], which our conversion does not confirm for this size. The points may count other failures than the line does (Kokolis et al. 2024).

> **Calculation.** Points and line in one study: 1,024 GPUs observed: 1 ÷ (1,024 × 7.9 h) = 124 for each million GPU-hours; 4,096 GPUs observed: 1 ÷ (4,096 × 10 h) = 24; Rate from all jobs above 128 GPUs: 34

**An estimate at a larger size.** The paper on 32,000 GPUs expects a failure every 18 minutes with 100,000 GPUs [Salpekar et al. 2026, Section 1 Introduction]. This is a rate of 33, almost three times the 12 that it measured, and it gives no reason for the increase (Salpekar et al. 2026).

**To remember.** Convert every number of a report to interruptions for each million GPU-hours. If two of them do not agree, they count different things, or one of them is rounded or wrong.

### One bad day, or a real change?

A rate is also used to supervise a running job. Suppose that it was interrupted six times on Monday and thirteen times on Tuesday.

At the average of 7.8 a day, chance alone produces days with very different numbers. If the interruptions are independent and the rate is constant, about 95% of the days lie within the average plus or minus twice its square root. This is the rule for a count in another form. Here it gives 7.8 ± 5.6, or about 2 to 13. The exact range is 3 to 14, because whole numbers are counted and high values are somewhat more frequent than the rule assumes. A day with 13 is therefore no proof of a problem. Over a whole week the variation is smaller in relation to the average: 54 are expected, and by both calculations about 95% of the weeks have between 40 and 69.

> **Calculation.** Range for one day and for one week at Llama 3’s rate: Day, by the rule: 7.8 ± 2 × √7.8 = 7.8 ± 5.6, or 2 to 13; exact: 3 to 14; Week, by the rule: 54 ± 2 × √54 = 54 ± 15, or 40 to 69; exact: 40 to 69

Figure 2 shows a simulated run in which the rate never changes, and lets the reader introduce a real change.

**Figure 2.** Interruptions on each day of a simulated run of 54 days, at a constant rate of 7.8 a day. The number varies between days although nothing has changed. The shaded band, 3 to 14, contains at least 95% of the days at this rate. *Try:* double the rate from day 28 on. Single days still lie within the band, but the average of the following week is clearly higher. *Simplified:* interruptions are independent of each other. Real ones also occur in bursts (§6).

If the rate doubles, one week is sufficient to detect it. An increase by a fifth, from 54 to 65 a week, remains within the range of a single week, so several weeks have to be compared. If interruptions occur in bursts (§6), these ranges are too narrow. A week above the range is then a reason to examine the causes, and not yet proof that the average rate has changed.

The causes can show a change earlier than the count, for example if four of the thirteen interruptions on Tuesday came from the same server or had the same rare message.

**To remember.** Compare weeks and not single days, and examine whether the additional interruptions share a server or a cause.

## 3. Kinds of faults and their causes

**In short.** Three questions order the faults of a training job: how many servers one fault affects, whether the job notices it, and whether it returns. In the run of Llama 3, about two thirds of the interruptions were caused by GPUs and their memory, and the rest by software, network, servers, and maintenance. The removal of one cause helps less than one might expect, because the others remain. The error message that users see can name the network, although a GPU is the cause.

A rate states how often a job is interrupted and not why. Repair and recovery depend on the cause.

### Three questions about a fault

**How far does it reach?** A fault in a GPU affects one server directly. A fault in a switch affects all servers connected to it, and a fault in the storage or in the program affects the whole job. In a synchronous job each of them stops everything. The reach nevertheless determines how much has to be replaced before the job can continue, and which copies of its state have survived.

**Does the job notice it?** Some faults end a process with a message, as a *crash* does. Others lead to a *hang*, in which processes wait without a message (see Lecture 1.5 §6). A slow part reduces the throughput and stops nothing. A processor that calculates wrongly without any report changes only the results. This last kind is called silent data corruption.

**Does it return?** A *transient* fault disappears by itself, for example when a cable loses its connection for a second. A *permanent* fault remains until the part is repaired or replaced. An *intermittent* fault, such as one caused by a loose contact, comes and goes, and is the most difficult to find. A restart on the same servers is the right response to the first kind only.

The following table applies the three questions to typical faults. It is our summary.

| Fault                                 | Reach                        | How the job notices it           | Does it return?                                            | Treated in      |
|:--------------------------------------|:-----------------------------|:---------------------------------|:-----------------------------------------------------------|:----------------|
| GPU no longer visible to its server   | one server                   | crash or hang                    | yes, until repaired                                        | Lecture 5.3     |
| Memory error that cannot be corrected | one GPU                      | crash                            | seldom after the bad row has been replaced, which can fail | §4              |
| Network cable that fails for seconds  | one server                   | short pause or crash             | irregularly                                                | Lecture 5.3     |
| Failed switch                         | all connected servers        | hang or crash                    | yes, until replaced                                        | §5              |
| Storage that does not answer          | the whole job                | hang when data are read or saved | until the service works again                              | Lecture 5.5     |
| Mistake in the program                | the whole job                | crash, hang, or wrong results    | often at the same step                                     | Lecture 1.5     |
| Slow GPU                              | one GPU, but all wait for it | lower throughput, no message     | yes                                                        | §5, Lecture 5.3 |
| Wrong result without a report         | one GPU, then all            | often not at all                 | rarely and irregularly                                     | Lecture 5.4     |

**To remember.** Ask of every fault how far it reaches, whether the job notices it, and whether it returns. The answers determine the response, often before the exact cause is known.

### Causes in two large runs

Meta assigned each of the 419 interruptions of Llama 3 to a component. The largest group is faulty GPUs, with 148 cases [Grattafiori et al. 2024, Table 5], or 35%. The stacked memory beside the GPU (HBM3) follows with 72 [Grattafiori et al. 2024, Table 5], or 17%. Together with four smaller groups, causes in the GPU account for 268 interruptions, or 64%. The remaining third is divided among many causes: software bugs with 54 [Grattafiori et al. 2024, Table 5], switches and cables of the network with 35 [Grattafiori et al. 2024, Table 5], unplanned maintenance of servers with 32 [Grattafiori et al. 2024, Table 5], and several others.

> **Calculation.** Causes in the run of Llama 3, from the counts: GPU causes: 148 + 72 + 19 + 17 + 6 + 6 = 268, ÷ 419 = 64%; Faulty GPUs: 148 ÷ 419 = 35%; GPU memory in stacks (HBM3): 72 ÷ 419 = 17%

A later table from Meta, for a job on about 32,000 GPUs, shows how the order can change. There, the stacked GPU memory was the largest cause with 155 of 678 interruptions, before devices on the internal bus of the server (PCIe) with 122 [Salpekar et al. 2026, Table 1]. Faulty GPUs caused only 50. Meta attributes this decrease to its work on individual kinds of failure and to the removal of GPUs that behaved badly [Salpekar et al. 2026, Section 2.2 Hardware Reliability]. The bus had caused hardly any problems before, and one of the reasons for the increase was a fault in the firmware of the servers’ solid-state drives [Salpekar et al. 2026, Section 2.2 Hardware Reliability].

A larger share does not imply a higher rate. The share of the stacked memory increased from 17% to 23%, but its interruptions for each million GPU-hours decreased from 3.4 to about 2.7, if a server of the later run has eight GPUs. Its share increased because faulty GPUs had become much rarer.

> **Calculation.** Rate of interruptions by the stacked memory: Llama 3: 72 ÷ 21.2 million GPU-hours = 3.4 for each million; Later run: 155 ÷ 678 = 23%, and 23% of 12 = 2.7, if a server has 8 GPUs

Figure 3 compares the causes in the two runs. GPUs and their memory are the first suspects, with 64% of the interruptions in one run and 37% in the other. The rest, however, is not small. For Llama 3 it is divided among many causes, the largest with 13%. In the later run, the PCIe devices, which had been negligible before, reached 18%. Both tables come from the same company, and we found no comparable table of another one for a run of this size.

> **Calculation.** GPU causes in the later run: 155 + 50 + 37 + 8 + 1 = 251, ÷ 678 = 37%

**Figure 3.** Causes of the 419 unexpected interruptions of Llama 3. Causes in the GPU are shown in blue. *Try:* remove all causes in the GPU. The job is then interrupted every 8.6 hours instead of every 3.1, by the many causes that remain. Then switch to Meta’s later run, in which the GPU causes have a smaller share. *Simplified:* each interruption has one cause, and the removal of a cause does not change the others. Small rows of both tables are combined, and the assignment of the causes of the later run to these groups is ours.

**To remember.** In two large runs, causes in the GPU and its memory accounted for about two thirds and more than one third of the interruptions. No single cause accounted for more than about 35%.

Causes in four other fleets

Clusters with many jobs of different sizes show other causes, because each table also reflects how its operator assigns them.

| Fleet                                                              | What was counted                                                                  | Largest groups                                                                                                                                                                                                                                                               |
|:-------------------------------------------------------------------|:----------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| ByteDance, 778,135 jobs in three months [Wan et al. 2025, Table 1] | incidents, by symptom                                                             | errors of the GPU software interface CUDA, 36% [Wan et al. 2025, Table 1], restarts by users to change code or data, 17% [Wan et al. 2025, Table 1], overloaded CPU, 11%, memory of the CPU exhausted, 10% [Wan et al. 2025, Table 1], hangs, 10% [Wan et al. 2025, Table 1] |
| Shanghai AI Laboratory, Acme (Hu et al. 2024b)                     | failed jobs and the GPU time they used                                            | infrastructure: 11% of the failed jobs, but 82% of the GPU time [Hu et al. 2024b, Section 5.2 Failure Characterization], whereas mistakes in scripts are the most frequent [Hu et al. 2024b, Section 5.1 Failure Category]                                                   |
| Meta, two research clusters (Kokolis et al. 2024)                  | failures of servers, and failed jobs with a serious fault found by a health check | network, file system, and GPUs [Kokolis et al. 2024, III Understanding Lay of the Land of Large-Scale ML Training Clusters], with many failures not assigned                                                                                                                 |
| Cluster of Kang et al., 504 GPUs (Kang et al. 2026a)               | failure events, without faults of network cards                                   | connections between the GPUs of a server (NVLink), 5 of 17 [Kang et al. 2026a, Table 2]                                                                                                                                                                                      |

Three observations help in reading such tables. In the cluster of the Shanghai AI Laboratory, most failed jobs had a mistake in a script, whereas the hardware and the services around it stopped the jobs that had used most of the GPU time. The two ways of counting thus lead to different priorities. A symptom is not a cause, as the next paragraph shows. And the number of cases is often small. With 5 of 17 events, the true share can lie anywhere between about 10% and 56%.

A message about the memory of a GPU can result from a defect of the memory or from a mistake in a program [Wan et al. 2025, 2.3. Challenges to Achieve High ETTR]. ByteDance examined 62 cases of such illegal accesses in jobs on more than 2,000 GPUs. In 21 the infrastructure was the cause, and in 41 the code of the users [Wan et al. 2025, Table 2].

**To remember.** A table of causes describes one fleet, its mixture of jobs, and its rules of assignment. Use it as a list of suspects and not as a forecast for your own cluster.

How the causes were assigned, and a table whose percentages do not match its counts

**The later run.** The assignment to groups is ours, so 37% is a rough value. It includes 37 interruptions by wrong numbers. It excludes the devices on the PCIe bus, although some of these faults concerned GPUs [Salpekar et al. 2026, Section 2.2 Hardware Reliability].

**Llama 3.** The shares in this lecture are calculated from the counts in Meta’s table, because one of the printed percentages is probably wrong.

The table states 148 cases and 30.1% for faulty GPUs. But 148 of 419 is 35.3%. The printed percentages of all rows add up to only 94.9%, and the missing five points are about the difference in this row. The counts, in contrast, add up to 419. The text of the report states 58.7% for all issues of GPUs [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…], which is the sum of the printed values. The counts give 64%.

The report also attributes about 78% of the interruptions to confirmed or suspected hardware issues [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…]. This value cannot be derived exactly from the rows. By the report’s definition it includes the components of the GPU and the server, silent data corruption, and unplanned maintenance. These rows give 77%. With the switches and cables of the network it would be 85%.

**To remember.** Recalculate the percentages of a table before you use them. The addition of the rows takes a minute and finds most slips.

### What the removal of a cause gains

The possible gain from the removal of a cause can be estimated in advance, as Lecture 1.4 §5 does for the throughput. If a cause accounts for a share $s$ of the interruptions and is removed completely, the remaining share is $1-s$, and the interval becomes $1/(1-s)$ times as long. For the faulty GPUs of Llama 3, with a share of 35%, this is a factor of 1.55, so an interval of 4.8 hours instead of 3.1. Without any memory error of the GPU it would be 4.0 hours, and without any cause in the GPU 8.6 hours. The gain is considerable, but the job would still be interrupted almost three times a day.

> **Calculation.** Interval after a cause is removed, Llama 3: Without faulty GPUs: 419 − 148 = 271; 1,296 h ÷ 271 = 4.8 h, or 1.55 times as long; Without memory errors of the GPU: 419 − 72 − 19 = 328; 4.0 h, or 1.28 times; Without any GPU cause: 419 − 268 = 151; 8.6 h, or 2.77 times

Growth consumes such gains quickly. A job of eight times the size, without a single failure of a GPU, would be interrupted about every hour. Every large job therefore needs a fast recovery as well as good hardware.

> **Calculation.** No GPU cause, eight times the size: 8.6 h ÷ 8 = 1.1 h

A rare fault that takes a day to find can cost more than a frequent one that is handled in minutes. In Meta’s later run, 37 interruptions were caused by wrong numbers, and the search for each origin took between several hours and several days [Salpekar et al. 2026, Section 2.2 Hardware Reliability]. A log should therefore also contain the lost time.

**To remember.** The removal of a cause with the share s makes the interval 1/(1 − s) times as long. A cause of a third gives a factor of 1.5, and all others remain.

### Symptoms and causes

The message with which a job ends often points in the wrong direction. The reason is the synchronous form of the training. If one process crashes, all others wait for its data in a common operation of the network. After some time they stop as well, with a message about a failed communication. One faulty GPU thus produces a few messages about itself, and thousands about the network.

A report on Alibaba’s cloud quantifies this for one job on 4,096 GPUs, with 40 crashes in a month. To the users, most of the crashes appeared as errors of NCCL, the library for the communication between GPUs [Dong et al. 2024a, II-C The Quantitative Analyses of Job Crashes]. In the paper’s table these are 87.5%. When the engineers traced the origins, about 82.5% of the errors were confined to single servers or devices [Dong et al. 2024a, II-C The Quantitative Analyses of Job Crashes]. The cluster was new, so defective parts may have been more frequent than usual.

> **Calculation.** Share of crashes confined to one server or device: 12.5% × 100% + 27.5% × 100% + 20% × 75% + 27.5% × 81.8% + 12.5% × 40% = 82.5%; Crashes that users saw as errors of NCCL: 12.5% + 27.5% + 20% + 27.5% = 87.5%

The most frequent message is therefore not the most informative one. After a crash, the earliest message usually leads to the cause. In a hang this rule fails, because the first process that reports a timeout is rarely the one at fault (see Lecture 1.5 §6). There, the process that is missing in the common operation has to be identified. Lecture 5.3 describes how it is found among thousands.

**To remember.** Thousands of messages about the network can be the consequence of one failed process. After a crash, search for the process that failed first, and in a hang for the one that is missing.

## 4. From a memory error to an interruption

**In short.** GPU memory stores extra bits, with which it corrects a single wrong bit and detects two. If an error cannot be corrected, the programs that used the faulty address are terminated, and at the next reset of the GPU a spare row replaces the faulty one. This protects the GPU and other programs, but the terminated program is part of the training job, so the job is interrupted.

Errors of the GPU memory were the second most frequent cause in the run of Llama 3 and the most frequent one in Meta’s later run. They show that a protection that works well for the hardware may not protect the job.

### Errors that the memory corrects

The memory of a GPU consists of billions of cells, and each of them can lose its value, for example when a particle from the surroundings hits it. The memory therefore stores additional bits with each group of data bits, called a word. They form an error-correcting code (ECC). The additional bits are computed from the data when a word is written, and are checked when it is read.

The usual code corrects every single wrong bit in a word and detects two [Zhu et al. 2025c, 2.2. GPU Architecture]. A single wrong bit produces a pattern that belongs to only one position, so the bit can be reversed. Two wrong bits produce a pattern that could have resulted from several pairs. The memory then detects that the word is wrong, but not which bits. Three or more wrong bits in one word are rare, but this code does not reliably detect them.

After a correction the program continues. The 16,384 GPUs of Llama 3 have 80 GB each, or 1.3 PB in total. Without the code, every changed bit in this memory could alter the training or stop it.

> **Calculation.** Memory of the job: 16,384 GPUs × 80 GB = 1.3 million GB, or 1.3 PB

**To remember.** A single wrong bit in a word is corrected without any effect on the job. Two wrong bits in one word are detected but cannot be corrected.

### Errors that it cannot correct

An uncorrectable error starts a sequence of measures. A study of Delta, a cluster at the American centre NCSA with A100 and H100 GPUs, describes it for these two types (Cui et al. 2025a).

1.  **The error is reported.** The driver of the GPU writes a numbered message, called an Xid error, to the log of the server.
2.  **The row is marked for replacement.** The GPU has spare rows of memory. A spare row takes the place of the faulty one, but only at the next reset of the GPU [Cui et al. 2025a, 2.4. NVIDIA GPU Error Management]. This is called row remapping.
3.  **The faulty region is no longer used.** Until then, the GPU excludes the affected part of its memory without a reset [Cui et al. 2025a, 2.4. NVIDIA GPU Error Management].
4.  **The programs concerned are terminated.** All processes that used the faulty address are stopped, so that the error does not spread to others [Cui et al. 2025a, 2.4. NVIDIA GPU Error Management]. This is called *containment*.

Judged by the state of the GPU, the measures succeed. On the H100s of Delta, which share a module with a CPU and were observed for 146 days, the effects of uncorrectable errors were limited in 92% of the cases, and the GPU remained usable [Cui et al. 2025a, 4.2. GPU Error Propagation, ‘4.2.1. GPU Memory-Error Propagation’]. In the other 8%, the containment failed.

For a training job the result is different. The terminated process is one of its own, and the others cannot continue without it. In Delta, every job that met a contained memory error failed, five of five on each type of GPU [Cui et al. 2025a, Table 2]. Ten jobs are a small sample, but the mechanism explains the result. The authors conclude that a contained error still terminates the job, and requires a restart of the server for a full recovery [Cui et al. 2025a, 4.3. Examples of Error Propagation to User Jobs].

In the run of Llama 3, 72 interruptions were assigned to the stacked memory. The report does not state the kind of error, but a corrected one would not have stopped the job. This is one for each 295,000 GPU-hours, or one in 34 years for a single GPU. The job nevertheless met one every 18 hours.

> **Calculation.** Memory errors that stopped Llama 3: 21.2 million GPU-hours ÷ 72 = about 295,000 GPU-hours, or 34 years of one GPU; In the job: 1,296 h ÷ 72 = one in 18 h

The values of 92% and of five in five do not contradict each other, because the first describes the GPU and the second the job.

**To remember.** Containment protects the GPU and other programs, but not the training job, which loses one of its processes and is interrupted. In a plan, count every uncorrectable error in data that a running job uses as one interruption.

Numbers in the log of the driver

The numbered messages of NVIDIA’s driver are the first evidence after a failure. The following list is based on the guide of a cloud provider, because we could not consult NVIDIA’s own catalogue.

| Number | Meaning                                                                                       | First response                                                                              |
|:-------|:----------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------|
| 48     | memory error that cannot be corrected [Google Cloud, Troubleshoot GPU VMs, GPU memory errors] | stop the programs, and reset the GPU or restart the server                                  |
| 94     | the error was contained                                                                       | restart the application [Google Cloud, Troubleshoot GPU VMs, GPU memory errors]             |
| 95     | the error was not contained                                                                   | stop all programs [Google Cloud, Troubleshoot GPU VMs, GPU memory errors] and reset the GPU |

The message 94 does not name the cause by itself, and has to be read together with others [Google Cloud, Troubleshoot GPU VMs, GPU memory errors]. Two more numbers occur often in reports on training: 79, a GPU that its server can no longer reach, and 145 and 149 for faults of the connections between GPUs [Kang et al. 2026a, Section 2.2 Failure Characteristics of Large-Scale Clusters].

**To remember.** The number states what the driver observed and not what caused it. Read all messages of the same minute together.

When a GPU is replaced

Spare rows are limited, so a GPU with repeated memory errors has to leave the cluster at some point.

On the A100 and the H100, 512 rows can be replaced [Cui et al. 2025a, 4.1. Error Statistics and Result Highlights]. A reseller’s note that quotes NVIDIA’s rules states that a GPU can be returned when a replacement of a row has failed [eurokommerz 2026, XID and row-remapping notes, When a memory error makes the card an RMA case]. This can happen long before the 512 rows are used, because one bank of the memory permits only eight [eurokommerz 2026, XID and row-remapping notes, When a memory error makes the card an RMA case].

Corrected errors can be a warning, but a weak one. On the cluster Perlmutter, single and double errors were correlated [Zhu et al. 2025c, 3.1. Overview of Errors]. But on Delta, most of the affected GPUs showed corrected errors for only one to three weeks [Zhu et al. 2025c, 3.4. Spatial and Temporal Behaviour], so an old count says little.

**To remember.** Observe how fast the number of errors of a GPU grows, and not only its total. Replace the GPU when a row can no longer be remapped.

Why newer GPUs may report more memory errors

In Delta, an uncorrectable memory error occurred on an H100 once in 88,768 hours, and on an A100 once in 283,271 hours [Cui et al. 2025a, 4.1. Error Statistics and Result Highlights]. The newer GPU thus had such errors 3.2 times as often. This seems to show that its memory is much worse.

The authors attribute the difference mainly to the larger capacity [Cui et al. 2025a, 4.1. Error Statistics and Result Highlights], since more cells offer more opportunities for an error. The H100s of Delta have 96 GB and its A100s 40 GB. By our calculation, the rate of the H100 for each gigabyte is higher by a factor of only 1.33.

> **Calculation.** Uncorrectable errors in Delta: Per GPU: 283,271 ÷ 88,768 = 3.2; Per gigabyte: H100 88,768 × 96 = 8.5 million GB-hours, A100 283,271 × 40 = 11.3 million; 11.3 ÷ 8.5 = 1.33; Memory: 96 ÷ 40 = 2.4

For the remaining difference, the authors offer a hypothesis: a lower signalling voltage, and more stacks of memory, which are harder to cool [Cui et al. 2025a, 4.1. Error Statistics and Result Highlights]. We see two further reasons for caution, which the study does not name for the memory. The H100s were observed for only 146 days, soon after their installation, against 895 days for the A100s [Cui et al. 2025a, 3.1. Data Sources], and new hardware fails more often (§6). They also belong to a special module that combines each GPU with a CPU. The comparison is therefore no general statement about the two types.

For a plan, the rate per GPU is the relevant one, whatever its reason. A job uses GPUs and not gigabytes. We infer that the memory errors of a new generation with more memory can become more frequent although the technology is no worse. An observation from Meta agrees with this, although it does not prove it: memory faults, in the stacked memory of the GPU and in the memory of the CPU (LPDDR), became a major source of interruptions as the GB300, with its larger memory, was introduced in large numbers [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc, Systematic Reduction of Interruptions].

**To remember.** Compare memory errors per gigabyte to judge the memory, and per GPU to plan a job.

#### Errors in other parts of the GPU (research level)

The memory is not the only part of a GPU that fails, and the pattern can differ between types. On Delta’s A100s, errors of the GPU system processor, a small controller that runs a part of the driver, left the GPU unusable in more than 99% of the cases [Cui et al. 2025a, 4.1. Error Statistics and Result Highlights]. Connections between the GPUs of a server (NVLink) failed 1,922 times, and 42% of these errors affected two or more GPUs [Cui et al. 2025a, 4.1. Error Statistics and Result Highlights]. Of the jobs that met such an error, however, only 43 of 80, or 54%, failed [Cui et al. 2025a, Table 2], possibly because the others were not using the connection at that moment. On the H100s, in a much shorter period, the study found three errors of the system processor [Cui et al. 2025a, 4.1. Error Statistics and Result Highlights] and none of NVLink.

The rate of memory errors itself depends on what is counted. Delta’s 88,768 hours correspond to 11 errors for each million GPU-hours, and the 72 interruptions of Llama 3 to 3.4. The first number counts every uncorrectable error on a GPU, whether or not a program needed the data. The second counts only those that interrupted one job, on H100s of another form. The two are therefore not a comparison of the memory of two clusters. They show the order of magnitude, and by how much a definition can change a rate.

> **Calculation.** Memory errors in two sources: Delta: 1 ÷ 88,768 h = 11 for each million GPU-hours; Llama 3: 72 ÷ 21.2 million = 3.4

In the later cluster of Kang and co-authors with B200s, errors of NVLink were the most frequent identified type, in 6 of 10 cases [Kang et al. 2026a, Section 4.1 Failure Detection and Precursor Analysis, ‘4.1.1 Analysis Scope and Failure C…]. Meta reports for its first racks with GB200s that signals on the NVLink connections were the main problem at the beginning [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc, Systematic Reduction of Interruptions]. A new generation therefore requires a new list of suspects, and a rate measured on the last one is only a starting point.

**To remember.** The part of a GPU that fails most often can differ between generations and between clusters. Do not transfer a table of causes to new hardware without a check.

## 5. How far a fault reaches, and faults that only slow the job

**In short.** Parts that many servers share, such as switches, racks, and storage, can fail for all of them at once. In a synchronous job every fault stops everything, but a fault with a large reach also requires more replacements and can destroy several copies of the state. Other faults stop nothing. A GPU that is a few percent too slow delays every step of the whole job, and within a day this can cost as much as several interruptions with a fast restart.

In §1, one GPU fails and the job stops. Some faults affect many servers at the same moment, and others do not stop the job at all.

### Shared parts

The set of parts that fail together because of one fault is called its reach, or blast radius. A faulty GPU affects its own server. A switch affects all servers connected to it, and a failure of the power or the cooling can affect a whole row of racks.

One lost GPU is enough to stop a synchronous job. The reach matters for what follows.

- **Replacement.** After the loss of one server, one spare server is sufficient. After the loss of a rack, a whole rack must be available.
- **Copies of the state.** A checkpoint can be kept in the memory of a second server (see Lecture 5.2). If one fault can stop both servers, the copy is lost together with the original.
- **Calculations.** If servers fail together, their failures are not independent, and the formulas of §1 no longer hold for them.

Google reported for its clusters with TPU v4 that on an average day 0.08% of the machines, 0.005% of the cables between the chips, and 0.04% of the optical switches fail [Zu et al. 2024 (TPUv4 resiliency), Section 5.2 Hardware Maintenance Automation]. A switch thus failed only half as often as a machine. But such a failure can affect all blocks of chips in the system [Zu et al. 2024 (TPUv4 resiliency), Section 5.2 Hardware Maintenance Automation], so Google gave it special attention: jobs can be configured to route their data around a failed switch.

**To remember.** Judge a shared part by its failure rate and by its reach. Keep spare servers and copies of the state where the same fault cannot affect them.

Racks in which 72 GPUs share their connections

The reach of a fault also depends on the design of the machine. In servers of the H100 generation, eight GPUs share the fast connections. In Meta’s newer racks 72 GPUs share them, which increases the reach of a fault nine times [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc, The 72-GPU Failure Domain], and a single switch inside the rack can affect all 72 [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc, Systematic Reduction of Interruptions]. Meta uses 64 of the 72 GPUs for the job and keeps eight as spares [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc, The 72-GPU Failure Domain]. The main reason is not the reach. The division of the training maps most efficiently onto groups whose size is a power of two [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc, The 72-GPU Failure Domain], and the remaining GPUs then serve as spares, so that a failed GPU is replaced immediately within its rack [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc, The 72-GPU Failure Domain]. Lecture 5.5 treats the choice of racks and spares.

**To remember.** Spare GPUs in the rack help if a GPU fails, but not if a fault affects the whole rack. For this rarer case, keep spare racks.

Many servers available at the same time: an example with TPUs

A job can start only when all of its servers work at once, and the probability of this falls quickly with their number.

If each of 1,024 hosts is available 99.9% of the time, and all are independent, all of them are available together during only 36% of the time. With 99% each, this practically never happens. Google states the same requirement: without a flexible network, a job on 1,024 hosts needs hosts with 99.9% availability, and with it 99% is sufficient [Zu et al. 2024 (TPUv4 resiliency), Section 2.1 Lessons from Static Pod Architectures]. The paper does not show this calculation.

> **Calculation.** All of 1,024 hosts at once: 99.9% each: 0.999 multiplied 1,024 times = 36%; 99% each: 0.99 multiplied 1,024 times = 0.0034%; One group of 16 hosts at 99%: 85%

The flexible network divides the system into blocks of 64 chips and connects any working blocks. The job then no longer needs particular blocks, but only a sufficient number of them. For a newer system with 144 blocks, Google calculates with a model that 130 are available during 95% of the month [Cluster reliability for trillion parameter models on TPUs, Scale of modern AI hardware]. By this calculation, a job that uses 130 blocks or fewer can start during at least 95% of the time, even if some of the other blocks are out of service.

**To remember.** Require a sufficient number of working parts and not particular ones. A small reserve then replaces an almost impossible reliability.

### Slow faults

Many parts are built with a reserve. A network has more links than it needs, and a transfer that fails is repeated. Such a reserve prevents a failure, but it can hide a defect: the part continues to work, only more slowly, and reports nothing. The literature calls this a gray failure, and this lecture a *slow fault*. A study from Microsoft describes how redundant parts lead to a gradual loss of performance in place of a clear state of good or bad [Xiong et al. 2024 (SuperBench), SuperBench: Improving Cloud AI Infrastructure Reliability with Proactive Validation].

In a synchronous job, the slowest member determines the speed of all others. Meta’s report on Llama 3 notes that such parts are hard to detect, and that a single one can slow down thousands of GPUs [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…].

**An example.** Assume that one GPU reduces the speed of the whole job by 4%. No message appears, and the loss decreases as usual. In a day this costs 58 minutes of the whole job. An interruption with a fast restart costs 12.5 minutes in the example of §1, so the slow GPU costs as much as almost five interruptions a day. With an hour of standstill, as assumed for a slow restart in §8, it still costs almost as much as one. If it remains undetected for a week, 6.7 hours are lost.

> **Calculation.** One slow GPU against a crash: 4% of 24 h = 58 minutes a day; Fast restart: 58 ÷ 12.5 = 4.6 interruptions; Slow restart: 58 ÷ 67.5 = 0.9 interruptions; In a week: 6.7 h

Tables of causes do not contain these losses, so a log also has to record the time for each step. If it increases and no change of the program explains it, the search begins with the server for which the others wait (see Lecture 1.4 §4 and Lecture 5.3).

**To remember.** Record the time for each step as well as the interruptions. A part that is a few percent too slow can cost as much as several interruptions, if restarts are fast.

Heat, climate, and power

Some causes lie outside the servers and affect many of them together.

Microsoft found 35 times as many defective network links in data centres in the tropics as in those at higher latitudes [Xiong et al. 2024 (SuperBench), Section 2.1 Massive Incidents in AI Infrastructure]. At the Shanghai AI Laboratory, one kind of training job heated the GPUs so much that errors of the memory and of NVLink followed [Hu et al. 2024b, Section 5.2 Failure Characterization]. In the run of Llama 3, the throughput varied by 1 to 2% with the time of day, because the GPUs reduce their clock frequency when it is warmer [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…].

The job also acts on its surroundings. If all GPUs wait for the same checkpoint and then continue, the power demand of the data centre changes by tens of megawatts at once [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…]. Lecture 5.6 treats the power supply.

**To remember.** If failures increase in many servers at the same time, examine what they share: cooling, power, network, and the last change of the software.

## 6. When the average misleads

**In short.** A constant rate is a simplification. New hardware fails more often than hardware that has been in use for some time, failures come in bursts, and a few servers cause a large share of them. The average remains suitable for the total number of interruptions in a long run. It is not suitable for a particular week or a particular server.

The calculations so far rest on two assumptions: failures are independent of each other, and their rate does not change. Both are wrong in detail.

### New hardware, bad weeks, and bad servers

**New hardware fails more often.** Defective parts and faulty connections show themselves early. Later the rate decreases, and it increases again when the hardware ages. Because of its shape, this course is called the *bathtub curve*. In Delta, the average time between errors in the whole system was only 0.15 hours during the tests before operation, and 1.4 hours afterwards [Cui et al. 2025a, 4.1. Error Statistics and Result Highlights], almost ten times as long. In operation, the error rate showed no clear trend [Cui et al. 2025a, 4.1. Error Statistics and Result Highlights], so an increase with age was not observed there.

A new *type* of machine has the same problem on a larger scale. In the first phase of Meta’s Prometheus, the interruptions reached a peak of almost 1,000 a day for 8,000 GPUs [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc, Systematic Reduction of Interruptions], a rate more than a hundred times as high as those in the table of §2. After a year of work, the average that Meta states for its training runs was within the range of the table (but see the box in §2).

> **Calculation.** Rate at the peak: 1,000 ÷ (8,000 GPUs × 24 h) = about 5,200 for each million GPU-hours

**Failures come in bursts.** In one of Meta’s research clusters, the monthly average of the rate varied between about 2.5 and 17.5 failures for each 1,000 servers and day [Kokolis et al. 2024, III Understanding Lay of the Land of Large-Scale ML Training Clusters], a factor of seven within one year. The recorded causes also changed: first a mistake in a driver, then faults of the file system, which became prominent after a new check for them [Kokolis et al. 2024, III Understanding Lay of the Land of Large-Scale ML Training Clusters], and later network links of a small number of servers [Kokolis et al. 2024, III Understanding Lay of the Land of Large-Scale ML Training Clusters]. Such a burst usually has a common cause, and it ends when this cause has been removed.

**A few servers fail again and again.** In Microsoft’s cloud, the average time from the first incident of a server to its second was 719 hours, and after the twentieth incident only 152 hours [Xiong et al. 2024 (SuperBench), Section 2.2 Observations on Hardware Redundancies]. The authors explain this by a gradual degradation of the server. It is also possible that only servers that were bad from the beginning reach a twentieth incident. In Meta’s later run, all 37 interruptions with wrong numbers were traced to seven servers [Salpekar et al. 2026, Section 2.2 Hardware Reliability] of about 4,000.

**To remember.** Expect more interruptions during the first weeks of a cluster and with a new type of machine. If the rate increases, look first for a common cause, and then for servers that appear repeatedly.

A new cluster among nine

Li and co-authors, who trained one model on nine clusters with processors of the type NPU, counted 31 failures in a newly established cluster, and fewer than five in each of the others [Di-PS: System-Algorithm Co-Design for Asynchronous and Heter, Section 2.1 Challenges of Cross-cluster LLMTraining]. They name the short time of testing under load as the main reason [Di-PS: System-Algorithm Co-Design for Asynchronous and Heter, Section 4.3 Resilience and Fault-tolerance Mechanism].

The counts alone exaggerate the difference, because the new cluster was also the largest. For each million processor-hours it had 21 failures, against 0.7 to 3.9 in seven of the others. The eighth had 31, but this value rests on two failures.

> **Calculation.** Failures for each million processor-hours, from the number of processors and the mean interval: New cluster: 1 ÷ (2,176 × 0.9 days × 24 h) = 21; Seven clusters, in three rows of the table: 0.7, 1.4, and 3.9; One cluster with two failures: 1 ÷ (448 × 3.0 days × 24 h) = 31

**To remember.** Compare failures by the processor-hour here as well. A new cluster can fail more often, but a small number of failures permits no conclusion.

### What the average is still good for

The average rate is suitable for the total number of interruptions in a long run, provided that the cluster is in regular operation. Good and bad weeks are both included in it.

For a single week the average is a poor forecast. In a burst, slow restarts may hardly permit any progress. A plan therefore needs a reserve in time and a limit above which the job is stopped until the cause is known.

The calculation of the best checkpoint interval in Lecture 1.4 §3 assumes a constant rate. If the interruptions come in bursts, a fixed interval may no longer be the best one [Zhu et al. 2025c, 4.3. Determining Checkpoint Intervals]. Lecture 5.2 returns to this.

**To remember.** Use the average rate for the total of a long run. Do not use it to promise a quiet week, or to judge a single server.

A test for bursts, with memory errors as the example

Whether events occur at random or in bursts can be determined from the times between them.

At a constant rate, the standard deviation of these times equals their mean. The ratio of the two, the coefficient of variation, is therefore 1. If the events come in bursts, many times are very short and a few are very long, and the ratio is larger than 1.

A study of memory errors on three supercomputers gives both values (Zhu et al. 2025c). For single wrong bits, the mean time is 24.84 hours with a standard deviation of 67.85 on one of them, and 7.08 with 27.31 on another [Zhu et al. 2025c, Table 3], so the ratio is 2.7 and 3.9. For double errors, which interrupt programs, it is 1.3 and 1.8. Another number illustrates the same fact: on the first machine, about 71% of the days had no single error at all [Zhu et al. 2025c, 3.1. Overview of Errors], while on 1.55% of the days there were more than 1,000 [Zhu et al. 2025c, 3.1. Overview of Errors].

> **Calculation.** Coefficient of variation of the times between errors: One wrong bit: Delta 67.85 ÷ 24.84 = 2.7, Perlmutter 27.31 ÷ 7.08 = 3.9; Two wrong bits: Polaris 298.27 ÷ 228.23 = 1.3, Perlmutter 199.47 ÷ 109.97 = 1.8

A ratio close to 1 does not prove that the rate is constant. It only gives no reason to doubt it.

**To remember.** Calculate the mean and the standard deviation of the times between interruptions. If the second is much larger than the first, look for common causes.

#### Rates that fall with the time since the last failure (research level)

The exponential distribution of §1 has no memory. A more general form is the Weibull distribution, in which the probability that no failure has occurred until time $t$ is

$$
P(\text{none until } t) = e^{-(t/M_{\mathrm{W}})^{k_{\mathrm{W}}}} .
$$

The scale $M_{\mathrm{W}}$ has the unit of time. The shape $k_{\mathrm{W}}$ determines how the rate changes: it falls for a shape below 1, is constant for 1, and rises above 1 [Snir et al. 2014, Section 2.12 Statistical Models]. With a shape below 1, a failure is most likely shortly after the previous one, which describes bursts.

For older supercomputers with CPUs, a study at Los Alamos found that the exponential distribution fits poorly, and a Weibull distribution with a shape of 0.7 to 0.8 fits well [Snir et al. 2014, Section 2.12 Statistical Models]. In the first years of a system, however, no distribution fitted well [Snir et al. 2014, Section 2.12 Statistical Models]. We found no such analysis for the interruptions of a large job on GPUs.

The consequence concerns the checkpoints. For any continuous distribution other than the exponential one, the optimal strategy is not known [Benoit et al., Young/Daly overview, Section 2.3 Accuracy], and for a shape below 1 equal intervals are known not to be optimal [Benoit et al., Young/Daly overview, Section 2.3 Accuracy]. Intuitively, checkpoints should be more frequent directly after a failure and less frequent after a long quiet period.

**To remember.** Examine in your own log whether interruptions are more frequent shortly after a restart. If they are, save the first checkpoint after a restart early. For large jobs on GPUs we know no published analysis that settles this.

## 7. Keeping faults away from a job

**In short.** If one GPU in a thousand is bad, a job on 16,384 GPUs contains about 16 bad ones. Such parts have to be found before the job uses them. Tests before the operation, short checks between and during jobs, and an evaluation of the history of each server find different kinds of faults. After a failure, a restart on the same servers is right for a passing fault, and wrong for a server that has failed twice with the same symptom.

A job can avoid a bad server only if the defect is known.

### Why a large job always contains bad parts

Assume that one GPU in 1,000 has a defect that will stop a job soon. This is an assumption and not a measured value. A job of the size of Llama 3’s then contains about 16 such GPUs, and the chance that it contains none is less than one in ten million. A job on eight GPUs is free of them with a probability of more than 99%.

> **Calculation.** Bad GPUs in a job, one in 1,000: 16,384 ÷ 1,000 = 16 on average; Chance of none: 0.999 multiplied 16,384 times = 8 in 100 million; A job with 8 GPUs: 0.999 multiplied 8 times = 99.2%

**To remember.** A share of defects that small jobs hardly notice can make an undisturbed large job almost impossible. Test servers for the largest job that will use them.

### Checks before, between, and during jobs

Defects show under different conditions, so three kinds of checks are required.

**Before the operation.** New servers are run under high load for hours or days, so that early failures occur before a job depends on them. This burn-in is a part of the acceptance of a cluster, which Lecture 5.5 describes. It finds what fails early, and nothing that develops later.

**Between and during jobs.** A health check is a short automatic test of a server in service. In Meta’s research clusters such checks run every five minutes [Kokolis et al. 2024, II-C Observations on Cluster Infrastructure]. They examine for example whether the GPUs are accessible, whether their connections work, and whether uncorrectable memory errors have occurred [Kokolis et al. 2024, II-C Observations on Cluster Infrastructure]. A server that fails a serious check receives no further jobs until it has been repaired. Such a check must seldom raise a false alarm, or it empties the cluster. In Meta’s clusters, fewer than 1% of the jobs that ended successfully had seen a failed check [Kokolis et al. 2024, II-C Observations on Cluster Infrastructure].

**Over weeks.** Some servers pass every check and nevertheless stop one job after another. Meta calls them *lemon nodes*, servers that cause repeated failures and are not identified by the checks [Kokolis et al. 2024, IV-A Identifying and Repairing Lemon Nodes]. They can only be found by their history, which has to be recorded for each server. The search led to 40 of them in two clusters. After their removal, the share of large jobs that failed decreased from 14% to 4% [Kokolis et al. 2024, IV-A Identifying and Repairing Lemon Nodes]. Since this compares two periods in one organisation, other changes may have contributed.

**To remember.** Tests before the operation find early defects, health checks find defects with a clear sign, and only the history of a server finds the rest. A large cluster needs all three.

Servers that fail repeatedly: how Meta found them

The difficulty of the search is statistical, because each single server fails rarely.

A server with ten times the usual rate would, at the rate of Llama 3, still stop a job only about once in 26 days. Long observation is therefore needed before a server can be distinguished from an unlucky one [Kokolis et al. 2024, IV-A Identifying and Repairing Lemon Nodes]. Meta combined several signals of each server over 28 days, among them the number of failed jobs on one and on several servers, the number of different error messages, the repairs, and the times out of service [Kokolis et al. 2024, IV-A Identifying and Repairing Lemon Nodes]. Lists kept by users were less useful: many servers had been excluded by someone, with no strong relation to real failures [Kokolis et al. 2024, IV-A Identifying and Repairing Lemon Nodes].

The identified servers were 1.2% of one cluster, and 13% of its daily jobs ran on them [Kokolis et al. 2024, IV-A Identifying and Repairing Lemon Nodes]. Their defects were of many kinds: 28% in the GPU, 21% in the main memory, 15% in the bus, and the rest in six smaller groups [Kokolis et al. 2024, Table in IV-A Identifying and Repairing Lemon Nodes].

**To remember.** Record for each server the failed jobs, the messages, and the repairs. Without this history, a server that fails repeatedly cannot be distinguished from one that had bad luck.

Does testing in service pay for itself?

A test of a server costs time in which it does not train, so the frequency of the tests has to be justified.

Microsoft’s system SuperBench runs selected benchmarks on servers in service. In use for more than two years, it identified about 10% of the servers as defective [Xiong et al. 2024 (SuperBench), Section 1 Introduction]. One of the defects occurred only when a GPU calculated and communicated at the same time [Xiong et al. 2024 (SuperBench), Section 2.1 Massive Incidents in AI Infrastructure], as it does in training, and tests of single parts had missed it. In a simulation, the time between incidents became about 23 times as long as without any tests [Xiong et al. 2024 (SuperBench), Section 1 Introduction].

This factor is no measured value. The simulation assumes that the complete set of tests finds every defect in advance. We found no measurement of how much such tests lower the rate of interruptions of a large job in production.

**To remember.** Test servers with a load that resembles the training, in which calculation and communication overlap. Do not expect the factors of a simulation.

### Try again, or take the server out?

After an interruption, the job can restart on the same servers or on others. A restart on the same servers is sufficient if the fault was transient, and useless if it is permanent.

How often a restart is sufficient differs between reports. A study of training on Alibaba Cloud states that about 73% of the failures can be resolved by restarting the processes [He et al. 2023, Section 2.4 Opportunities]. In the cluster of Kang and co-authors, in contrast, eight of twelve sequences of automatic restarts failed in the end [Kang et al. 2026a, Section 4.3 Failure Patterns and Automated Recovery, ‘4.3.5 Limitations and Future Improv…], mostly because of problems in the software or the network. If the cause remains, repeated attempts only cost time: one job failed 30 times in succession because its restart met the same problem each time [Kang et al. 2026a, Section 4.3 Failure Patterns and Automated Recovery, ‘4.3.5 Limitations and Future Improv…].

The first evidence is the message. The same report distinguishes messages after which a server is isolated, such as a lost GPU, from others after which the job simply restarts [Kang et al. 2026a, Section 2.3 XID Error Classification and Recovery Strategies]. The second is the history. If the same server fails again with the same symptom, the fault is probably not transient. If the failure returns on other servers as well, the program or the data are the probable cause (see Lecture 5.3 §4).

A repetition can also occur by chance. In one week, the job of Llama 3 expects 54 interruptions on 2,048 servers. If each came from one of equally good servers, independently of the others, chance alone would produce at least one pair on the same server in about half of all weeks, and about 43 pairs in 54 days. This is an upper limit, because software and switches caused some of the interruptions. Two failures of one server within a week are thus weak evidence, unless they show the same rare symptom. About nine of the 54 interruptions are assigned to the stacked memory, and two of these fall on the same server by chance only about once in 50 weeks.

> **Calculation.** Pairs on one of 2,048 servers by chance: One week, 54 interruptions: 54 × 53 ÷ 2 ÷ 2,048 = 0.7; chance of at least one: 1 − e^(−0.7) = 50%; 54 days, 419 interruptions: 419 × 418 ÷ 2 ÷ 2,048 = 43; Only the 321 with causes in one server: 25 pairs, and at least one in 34% of the weeks; Stacked memory, 9.3 interruptions a week: 9.3² ÷ 2 ÷ 2,048 = 0.02, or one pair in about 47 weeks

In a large job it is often reasonable to remove a server too early rather than too late. A wrong suspicion costs one spare server for a few hours of tests, whereas a bad server that remains stops thousands of GPUs again.

**To remember.** Restart after a first failure without a clear sign of a defect. Remove the server if the message indicates broken hardware, or if the same symptom returns on it within days.

## 8. A plan for one job

**In short.** A plan estimates the number of interruptions and the time that they cost, each as a range. During the first week, the count is compared with the plan. If it is clearly too high, the interruptions are sorted by server and by cause, because this decides whether a few servers are removed or the whole plan is changed.

The following example uses invented circumstances and the measured rates of §2. A team wants to train on 4,096 H100 GPUs, or 512 servers, for 30 days. It has no rate of its own. The calculation assumes independent interruptions at a constant rate. For a cluster in regular operation this is a usable approximation, although bursts remain possible (§6).

**1. Estimate the number of interruptions.** The job uses 2.95 million GPU-hours. At 20 interruptions for each million, 59 are expected, or one in 12 hours. With the limits of 10 and 40, there are between 29 and 118.

> **Calculation.** Interruptions to expect: 4,096 GPUs × 30 days × 24 h = 2.95 million GPU-hours; × 20 for each million = 59, or one in 12 h; With 10 and 40 for each million: 29 and 118

**2. Estimate the lost time.** With a fast restart, each interruption costs 12.5 minutes, as in §1. In total this is 12 hours, or 1.7% of the 30 days. A restart can take much longer. For a job on 256 GPUs, a study of Alibaba Cloud describes a downtime of 68 minutes, of which 15 are repeated work [He et al. 2023, Section 1 Introduction]. For the slow case we therefore assume an hour of standstill and again 7.5 minutes of repeated work. The loss is then 66 hours, or 9%, and at the highest rate 18%. The time for the checkpoints themselves has to be added (see Lecture 5.2).

> **Calculation.** Time lost in 30 days: Fast restart: 59 × 12.5 minutes = 12 h, or 1.7%; An hour of standstill: 59 × (60 + 7.5) minutes = 66 h, or 9%; The same at 40 for each million: 18%

**3. Draw the conclusions.** The duration of the restart, which the team can influence, changes the result by a factor of about five, and the unknown rate by a factor of two in each direction. The team therefore measures the restart before the run, by stopping a test job on purpose. It also adds three days to the schedule, which cover a loss of 9%, and not the worst case.

**4. Compare in the first week.** By the plan, 14 interruptions are expected in the first seven days. By the rule of §2, about 95% of such weeks have between 6 and 21, and by the exact calculation between 7 and 21. The team counts 25. This is a rate of 36 for each million GPU-hours, with a range from 22 to 51 by the rule and from 24 to 54 exactly. The planned 20 is outside both. Either the rate is higher than planned, or the interruptions are not independent and have a common cause. The decision depends on how the 25 are distributed.

> **Calculation.** First week of the plan: 4,096 GPUs × 168 h = 0.688 million GPU-hours, × 20 = 14 interruptions; By the rule: 14 ± 2 × √14, or 6 to 21; exact: 7 to 21; 25 ÷ 0.688 million = 36 for each million; Its range by the rule: ± 2 ÷ √25 = 40%, or 22 to 51; exact: 24 to 54

- **Nine of them come from one server.** Chance cannot explain this, since with 512 equally good servers even three on the same one would be rare. The team removes the server. The other 16 correspond to a rate of 23, which agrees with the plan. [Calculation: Without the one server: 25 − 9 = 16; 16 ÷ 0.688 million = 23 for each million GPU-hours]
- **They come from 25 different servers but have the same message.** This suggests a common cause, such as a new driver, a setting of the network, or the cooling. The team examines the last change and reverses it, if possible, before the run continues.
- **They have different servers and different causes.** Then the cluster as a whole is less reliable than assumed. The team plans the next weeks with 36, saves more often, and informs those who depend on the date.

**A newly installed cluster.** Here the rate is not constant, and the published rates of §2 can be far too low for the first weeks. The team first completes the acceptance tests (see Lecture 5.5) and obtains a rough rate from a trial job of the planned size: five days give about ten interruptions at a rate of 20, and thus an uncertainty of about 60%. During the run it calculates the rate anew each week, since it can decrease while defective parts are removed. A single early week must not be extended to the whole run.

A log of interruptions has to contain at least the time, the server, the first message, the cause as far as it is known, and the time until the full speed returned.

**To remember.** Plan with a range, measure the restart before the run, and compare the count with the plan every week. On a new cluster, do not promise a date from published rates. Sort the interruptions by server and by cause before you decide.

Standstill and slower training after a restart: the run Beam

Standstill must be distinguished from slower training. In the run Beam, half of the restarts reached the first new step within 9.7 minutes [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’], but about an hour passed until the full speed had returned [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’]. During most of this hour the job trained, only more slowly. The report therefore counts this slower phase, but not the minutes before the first step, in the utilisation of the GPUs.

**To remember.** Calculate the standstill as lost time, and the slower training afterwards as lower utilisation. To count both together would charge the same hour twice.

## 9. Summary

**In short.** Interruptions of a large job are frequent because the small rates of many parts add up. They can be counted, compared by the GPU-hour, and planned for as a range. Causes, reach, and repetition determine the response, and the average hides new hardware, bursts, and bad servers.

- **Scale.** The rates of all parts of a synchronous job add up. In the run of Llama 3, there was one interruption for every 264 days of operation of a server, and the job of 2,048 servers was interrupted every 3.1 hours. If each interruption costs the same time, the lost work grows with the square of the job size.
- **Rate.** Divide the number of interruptions by the GPU-hours of the job, and state what was counted. The published rates compared in §2 lie between about 10 and 40 for each million GPU-hours, but some jobs and new clusters have much higher ones. For independent interruptions at a constant rate, a count of N determines the rate to within about 2 ÷ √N (95% range).
- **Kinds of faults.** Ask how far a fault reaches, whether the job notices it, and whether it returns. In two large runs of Meta, GPUs and their memory were the largest group of causes, but all the other causes together accounted for one third and almost two thirds of the interruptions.
- **Memory.** An uncorrectable error is contained in the GPU, but it terminates a process of the job. The job is therefore interrupted although the protection worked.
- **Slow faults.** A part that is a few percent too slow stops nothing and appears in no table of interruptions. The time for each step reveals it.
- **The average.** It is suitable for the total of a long run. New clusters, bursts, and servers that fail repeatedly deviate from it.
- **Prevention.** Tests before the operation, health checks, and the history of each server keep bad parts away from a job. Lectures 5.2 and 5.3 reduce the cost of the remaining interruptions.

## 10. Open questions

- **How does the rate change with new generations of hardware?** The rates in §2 cover several generations, but they come from different clusters and jobs, and were counted by different rules. We know no comparison in which the same team ran the same job on two generations.
- **How strongly do interruptions of large jobs cluster?** The times between the interruptions of one large job on GPUs have hardly been published, although a checkpoint schedule could use them.
- **How much does testing in service gain?** For the removal of repeatedly failing servers there is one comparison of two periods, and for regular tests a simulation.
- **What do slow faults cost in total?** Reports count interruptions, but seldom the hours that were lost while a job ran too slowly.

## 11. Check yourself

**Explain**

1.  A server interrupts a job less than twice a year on average. Why was a job on 2,048 such servers interrupted almost eight times a day?
2.  The memory of a GPU contained an uncorrectable error, and the GPU continued to work. Why was the training nevertheless interrupted?

**Estimate**

3.  A job is to run on 3,072 GPUs for 20 days. How many interruptions do you expect at 20 for each million GPU-hours, and how long is the average time between them? The job is in fact interrupted 18 times. What rate is this, and how certain is it?
4.  A cause accounts for 40% of the interruptions. By which factor does the interval increase if it is removed? The job is then doubled in size. What remains of the gain?

**Diagnose**

5.  A report states that a cluster of 100,000 GPUs has 3,000 interruptions a week, and in the same sentence that this is 30 for each 1,000 machines. Which of the two statements do you doubt, and how do you test it?
6.  A job reports 2,000 messages about a timeout of the network, all within a few minutes. One process has not written anything for a longer time. Where do you begin?

**Decide**

7.  A job with 7.8 interruptions a day on average had 12 yesterday. A colleague proposes to stop the run and to examine the cluster. What do you answer, and which data do you request?
8.  The same server interrupted the job on Monday and on Wednesday, both times with an uncorrectable memory error. All health checks pass. Do you keep it in the job?

Answers

1.  In a synchronous job every server can stop all others, so the rates add up. One interruption in 264 days, multiplied by 2,048 servers, is 7.8 a day (§1).
2.  The GPU contains the error by terminating the programs that used the faulty memory. One of them is a process of the job, and the others cannot continue without it (§4).
3.  3,072 × 480 h = 1.47 million GPU-hours, so 29 interruptions are expected, or one in 16 hours. The 18 give a rate of 12 for each million, with an uncertainty of about 2 ÷ √18 = 47%, so between about 6 and 18 (7 to 19 by the exact calculation). If the interruptions are independent, the job was probably more reliable than planned (§2).
4.  1 ÷ 0.6 = 1.67. At twice the size the interval is halved, so it is 0.83 times the original one. The growth has consumed more than the gain (§3).
5.  With eight GPUs in a server, 100,000 GPUs are 12,500 servers, and 30 for each 1,000 gives 375 a week. The first statement corresponds to a rate of 179 for each million GPU-hours, far above the published range, and the second to 22. The two agree only if a machine contains a single GPU. The second lies within the published range, which makes it more plausible but does not prove it. The paper has to be read for its definition of a machine (§2, box).
6.  With the silent process and its server. The timeouts are probably the consequence, because all others wait for it (§3).
7.  A day with 12 is within the range of chance, from 3 to 14. There is no reason to stop. Request the count of the last week, and the server and the cause of each of the 12 interruptions (§2).
8.  No. The symptom has returned on the same server within days, which would rarely happen by chance. Replace the server, examine the GPU, and record both events in its history. A passed check does not exclude the defect (§7).

## 12. Limits of the evidence

**In short.** The calculations are simple and their assumptions are known. The measured rates come from few organisations, use different definitions, and are mostly reported by the operators themselves. We know no table of causes for a run of more than 10,000 GPUs from outside Meta.

Four limitations restrict the conclusions.

- **Few organisations.** The two tables of causes for very large runs, and four of the six rows of rates, come from Meta.
- **Different definitions.** The rates in §2 count terminations, recoveries, failures of servers, and unexpected interruptions. Their conversion to one unit does not make them comparable. For some of them, we had to assume that a server has eight GPUs, or that all GPUs were in use the whole time.
- **Few independent measurements.** The studies of memory errors were made by universities and national laboratories. Most other numbers were published by the operators or manufacturers about their own systems, and none of the runs can be repeated.
- **Simplified models.** The calculations of §1, §2, §7, and §8 assume independent interruptions at a constant rate. §6 shows that both assumptions fail in detail. The costs of 12.5 and 67.5 minutes for each interruption are assumptions.

Statements without a coloured underline are common engineering knowledge or our own summary. This applies in particular to the three questions of §3, to their table, and to the decisions of §8.

**To remember.** The order of magnitude of the rates is well supported. The reasons for differences between single rates, companies, or types of GPU are not.

Table of evidence

The table lists each main result with its source.

| Result                                                         | Source                     | Kind of source                                      | Year       |
|:---------------------------------------------------------------|:---------------------------|:----------------------------------------------------|:-----------|
| 419 interruptions in 54 days, and their causes                 | Llama 3                    | technical report of the developer                   | 2024       |
| Rates, causes, health checks, and bad servers in two clusters  | Kokolis et al., Meta       | conference paper of the operator                    | 2024       |
| Rate and causes on about 32,000 GPUs, estimate for 100,000     | Salpekar et al., Meta      | preprint of the operator                            | 2026       |
| Peak, average, and goal in Prometheus                          | Meta                       | company post                                        | 2026       |
| 103 recoveries, and the duration of a restart                  | Beam                       | technical report of the developer                   | 2026       |
| Terminations, NVLink errors, and repeated restarts on 504 GPUs | Kang et al.                | preprint of the operator                            | 2026       |
| Restarts that resolve a failure, and their duration            | He et al., Alibaba Cloud   | preprint                                            | 2024       |
| Memory errors, containment, and early failures in Delta        | Cui et al.                 | study at a public centre                            | 2025       |
| Bursts of memory errors on three supercomputers                | Zhu et al.                 | study at public centres                             | 2025       |
| Reach of switches, and availability of many hosts              | Zu et al., Google          | conference paper of the operator                    | 2024       |
| Slow faults, repeated incidents, and tests in service          | Xiong et al., Microsoft    | conference paper of the operator, partly simulation | 2024       |
| Causes behind errors of communication                          | Dong et al., Alibaba       | preprint of the operator, 40 crashes                | 2024       |
| Symptoms and origins of failures                               | Wan et al., ByteDance      | paper of the operator                               | 2025       |
| Failures in a new cluster among nine                           | Li et al.                  | conference paper of the operator                    | 2026       |
| Statistical models                                             | Snir et al., Benoit et al. | review articles                                     | 2014, 2022 |

## Further reading

- Kokolis et al., *Revisiting Reliability in Large-Scale Machine Learning Research Clusters* (2024): the most complete public study of one operator, with rates, causes, health checks, and servers that fail repeatedly (Kokolis et al. 2024).
- Llama Team, *The Llama 3 Herd of Models* (2024), §3.3.4: two pages on the interruptions of the running example (Grattafiori et al. 2024).
- Cui et al. (2025), on the GPUs of Delta: what happens after a memory error, and how the A100 and the H100 differ (Cui et al. 2025a).
- Xiong et al., *SuperBench* (2024): slow faults, and tests that find them before a job does (Xiong et al. 2024 (SuperBench)).
- Meta, on Prometheus (2026): how the rate of a new type of machine was reduced over a year (Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc).

## References

- Benoit et al., Young/Daly overview. Checkpointing à la Young/Daly: An Overview. http://www.ittc.ku.edu/~sun/publications/ic322.pdf
- Chen et al. 2025b. Role-Based Fault Tolerance System for LLM RL Post-Training. https://arxiv.org/abs/2512.22492
- Cluster reliability for trillion parameter models on TPUs. Cluster reliability for trillion parameter models on TPUs. https://cloud.google.com/blog/products/compute/cluster-reliability-for-trillion-parameter-models-on-tpus
- Cui et al. 2025a. Story of Two GPUs: Characterizing the Resilience of Hopper H100 and Ampere A100 GPUs. https://arxiv.org/abs/2503.11901
- Di-PS: System-Algorithm Co-Design for Asynchronous and Heter. Di-PS: System-Algorithm Co-Design for Asynchronous and Heterogeneous Cross-cluster LLM Training at Scale. https://www.usenix.org/system/files/nsdi26-li-shengwei.pdf
- Dong et al. 2024a. Enhancing Large-Scale AI Training Efficiency: The C4 Solution for Real-Time Anomaly Detection and Communication Optimization. https://arxiv.org/abs/2406.04594
- eurokommerz 2026, XID and row-remapping notes. XID 94, 95, 48, 63: ECC Errors and Row Remapping. https://eurokommerz.at/blog/xid-94-95-ecc-errors-row-remapping/
- Google Cloud, Troubleshoot GPU VMs. Troubleshoot GPU VMs | Compute Engine. https://docs.cloud.google.com/compute/docs/troubleshooting/troubleshooting-gpus
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- He et al. 2023. Unicron: Economizing Self-Healing LLM Training at Scale. https://arxiv.org/abs/2401.00134
- Hu et al. 2024b. Characterization of Large Language Model Development in the Datacenter. https://arxiv.org/abs/2403.07648
- Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc. Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Supercluster. https://engineering.fb.com/2026/10/19/data-center-engineering/inside-prometheus-meta-gigawatt-scale-supercluster/
- Kang et al. 2026a. From Detection to Recovery: Operational Analysis on LLM Pre-training with 504 GPUs. https://arxiv.org/abs/2605.09370
- Kokolis et al. 2024. Revisiting Reliability in Large-Scale Machine Learning Research Clusters. https://arxiv.org/abs/2410.21680
- Salpekar et al. 2026. Training LLMs with Fault Tolerant HSDP on 100,000 GPUs. https://arxiv.org/abs/2602.00277
- Snir et al. 2014. Addressing Failures in Exascale Computing ∗. https://www.christian-engelmann.info/publications/snir14addressing.pdf
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Wan et al. 2025. Robust LLM Training Infrastructure at ByteDance. https://arxiv.org/abs/2509.16293
- Xiong et al. 2024 (SuperBench). SuperBench: Improving Cloud AI Infrastructure Reliability with Proactive Validation. https://www.usenix.org/system/files/atc24-xiong.pdf
- Zhu et al. 2025c. Understanding the Landscape of Ampere GPU Memory Errors. https://arxiv.org/abs/2508.03513
- Zu et al. 2024 (TPUv4 resiliency). Resiliency at Scale: Managing Google's TPUv4 Machine Learning Supercomputer. https://www.usenix.org/system/files/nsdi24-zu.pdf
