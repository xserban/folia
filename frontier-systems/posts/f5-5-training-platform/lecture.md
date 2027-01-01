# The training platform

Source: https://xserban.github.io/folia/frontier-systems/posts/f5-5-training-platform/ · Version 0.13 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Choudhury et al. 2024 (MAST), Section 5.2 Effectiveness of Global ML Scheduling], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a training platform assigns servers to jobs, shares them between teams, stores their data, and tests them before use. This lecture builds on 0.2 (the components of a stack), 5.1 (failures), 5.2 (checkpoints), and 5.3 (recovery).*

## Introduction

A researcher who trains a model on one server needs a free server. A job on 2,048 servers needs 2,048 of them at the same moment, connected in a suitable way, tested beforehand, and joined to a storage system that all of them can use at once. On a shared cluster, other teams want the same servers. The system that settles these questions is the *training platform*. It decides which job runs where and when, it provides the storage, and it admits only servers that have passed their tests.

Lecture 0.2 introduced two of its parts, the scheduler and the storage system, as components that all work on a cluster shares (see Lecture 0.2 §2). It described what they exchange with the other components. The present lecture examines how they decide, and what their decisions cost. The previous lectures of Part 5 began with a job that was already running. Here the time before a job, between jobs, and after a failure is the subject.

**Running examples.** The first is a job of our own invention on a cluster of 16 servers. It is small enough that every decision can be followed by hand. The second is the running example of Part 5, a job of the size of Llama 3 405B with 16,384 GPUs in 2,048 servers. Here it is placed on a hypothetical cluster of 2,304 servers, an eighth more than it needs.

**Outline.** The background separates three meanings of a “used” cluster. §1 follows the small job from its submission to the release of its servers. §2 explains why a large job is hard to place, and §3 how long a platform itself takes to start one. §4 treats the sharing of a cluster between teams, and §5 its storage. §6 describes how a new cluster is tested, and §7 what remains wrong after the tests. §8 compares seven platforms as their operators describe them.

**To remember.** A large job needs all its servers at once. Most tasks of a training platform follow from this one requirement.

## Background: assigned, busy, and useful

**In short.** A server can be assigned to a job without computing, and it can compute without contributing to the result. A percentage that is called utilisation can refer to any of these states. Schedulers usually report the share of server-hours that are assigned.

### Three ways to count a used server

A *scheduler* keeps the waiting jobs in a *queue* and assigns servers to them. How well it does so is often summarised in one percentage. Such a percentage can count three different things.

| Quantity        | What counts as used                  | What it does not show                                         |
|:----------------|:-------------------------------------|:--------------------------------------------------------------|
| Allocation rate | the server is assigned to a job      | whether the job computes                                      |
| Busy time       | a program runs on the GPU            | how much of the GPU it uses (see Lecture 1.4 §1)              |
| Useful share    | the work remains in the final result | how fast the job computed in these hours (see Lecture 1.4 §2) |

Meta’s scheduler MAST, for example, reports an average allocation rate of 98% for its GPU servers. It is defined as the hours assigned to jobs, divided by the hours available [Choudhury et al. 2024 (MAST), Section 5.2 Effectiveness of Global ML Scheduling], and its authors add that assigned GPUs may still be underused [Choudhury et al. 2024 (MAST), Section 5.2 Effectiveness of Global ML Scheduling]. DeepSeek reported 99% utilisation [An et al. 2024b, VI-C HAI Platform: a Time-Sharing Scheduling Platform] for a cluster of 2024 without a definition, so the two values cannot be compared.

The distinction is more than a matter of words. Two jobs can each hold half of a cluster and wait for the other half (§2). The allocation rate is then 100%, and the useful share is zero.

**To remember.** Ask what a percentage counts. A cluster can be completely assigned and do no useful work.

## 1. One job from submission to release

**In short.** We follow a job on 8 of 16 servers. It waits four hours because too few servers are free, while two smaller jobs use the free ones. It starts on two complete racks. After a server fails, the platform replaces it from the servers that are free at that moment, and the job repeats half an hour of work. It ends 15 hours after the submission, although it contains only 10 hours of work.

The cluster of this section has 16 servers with eight GPUs each, in four racks of four. All jobs and times are invented. The decisions are the same as in a large cluster, but here they can be checked by hand.

### The request, and four hours of waiting

At 9:00 a researcher submits a training job. The request contains what the scheduler has to know: 8 servers, a *time limit* of 12 hours, and the program to start. The job contains 10 hours of work. The researcher asks for 12 hours, because the scheduler stops a job that reaches its limit.

Two jobs are running at 9:00. Job A holds 6 servers until 13:00, and job B holds 4 until 15:00. Six servers are free, two fewer than our job requires, so it has to wait. The scheduler knows the limits of the running jobs and can therefore predict when enough servers will be free. This is at 13:00, when A ends. It makes a *reservation* for our job at this time.

Three smaller jobs were submitted after ours. Without further rules they would wait behind it, and six servers would be idle for four hours. The scheduler can do better, because it knows their limits too.

| Job | Servers | Time limit | Decision at 9:00                                                                                                                                                     |
|:----|--------:|-----------:|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| C   |       2 |        3 h | starts, because it ends at 12:00, before the reservation                                                                                                             |
| D   |       4 |       10 h | starts, although it runs beyond 13:00. Of the 12 servers that are free or will be freed by then, our job needs only 8, so 4 are left over                            |
| E   |       2 |        6 h | waits. At 12:00 it could use the servers of C, but it would hold them until 18:00. The 4 servers left over at 13:00 already belong to D, so our job would be delayed |

This rule is called backfill: a job may start before others that wait ahead of it if this does not delay the reserved start. Our job begins at 13:00 in either case. The idle time before its start, however, falls from 24 server-hours to 2.

> **Calculation.** Idle server-hours until 13:00: Nobody goes first: 6 servers × 4 h = 24; With jobs C and D: 2 servers × 1 h = 2 (12:00 to 13:00)

The rule depends entirely on the time limits. If job C had asked for 24 hours “to be safe”, it could still have started at 9:00, but at the expense of D. Twelve servers will be free at 13:00 only if none of the six that are free now is occupied beyond that time. Our job needs eight of the twelve, so jobs that run beyond 13:00 may hold four servers together. With a limit of 3 hours, C does not count among them, and D can take all four. With a limit of 24 hours, C takes two of the four. Job E can start at once on the other two, whereas D, which needs four, has to wait until 15:00.

Limits that are too long can also delay our job. Suppose that A ends two hours before its limit, at 11:00. Its six servers are then free, but D and C still run, and our job lacks two servers until C ends at 12:00. If nobody had gone first, it would have started at 11:00. Backfill thus keeps the *predicted* start, but it can prevent an earlier one. The documentation of Slurm, a scheduler that many research clusters use, therefore calls reasonably accurate limits important for backfill [Slurm, scheduling guide, Backfill Scheduling].

**To remember.** State a realistic time limit. The scheduler plans with it, and a short job with an accurate limit can start in a gap that others leave.

### Placement in racks

At 13:00 the scheduler has to decide which servers the job receives. The place matters, because servers in one rack are often connected better than servers in different racks (see Lecture 1.2 §5), and a job that is spread over many racks shares their connections with other jobs.

Whether complete racks are free at 13:00 was decided four hours earlier. At 9:00, rack 3 and half of rack 2 were free. The scheduler placed job C in the half rack and job D in the complete one. When A and C have ended, racks 1 and 2 are empty, and our job receives both.

Had the scheduler distributed C and D over both racks, the number of free servers at 13:00 would be the same. They would lie in three racks, and no choice at 13:00 could change this. Figure 1 shows both cases.

**Figure 1.** One day of a cluster with 16 servers. Our job waits until 13:00, runs on two complete racks, and is interrupted once. The small jobs C and D use the free servers before it starts and do not delay it. *Try:* select “nobody goes first” and compare the empty area before 13:00. Then select “small jobs spread over the racks” and count the racks that our job occupies. *Simplified:* all jobs but ours end exactly at their time limits, and the place of a job does not change its speed. All values are invented.

**To remember.** The placement of small jobs determines what is left for a large one. Fill partly used racks first, and keep complete racks free.

### Start, interruption, and restart

**Start.** At 13:00 the servers are assigned, but nothing is trained yet. The platform starts the program on all eight servers, the processes find each other, and the data are opened. We assume 10 minutes for this. The first step runs at 13:10. From then on the job saves a checkpoint every hour. (We neglect the time that a checkpoint takes, see Lecture 5.2.)

**Interruption.** At 17:40 one server in rack 2 fails. The remaining seven wait for it. After 10 minutes the failure is noticed, and three decisions follow.

1.  The failed server is removed from the servers that can be assigned. Until it has been repaired and tested, no job receives it (§6).
2.  The job needs a replacement. Until 15:00 no server was free. Then job B ended, and job E started on two of its four servers in rack 4. The other two are free, and one of them joins our job.
3.  The job starts again on the seven old servers and the new one, and loads the last checkpoint, which was saved at 17:10.

**Restart.** The second start takes 10 minutes as well, and training continues at 18:00. Of the 4.5 hours since the first step, 4 are kept and 30 minutes are repeated.

Two circumstances kept this interruption short. A server happened to be free, and a new allocation of all eight servers was not necessary. Without a free server, the seven others would have waited for the end of a job, or the job would have returned to the queue. Large jobs therefore keep spare servers of their own (see Lecture 5.3 §4). The replacement also has a price: our job now occupies three racks and not two.

**To remember.** A platform can replace a failed server quickly only if a tested one is free. Provide it before the failure, and keep the rest of the job in place.

### Release of the servers

At 24:00 the 10 hours of work are complete, and the servers return to the scheduler. The time limit was 1:00, so one hour was in reserve. With a limit of 10 hours, exactly the work that the job contains, it would have been stopped at 23:00 and not have finished.

What did the job cost? It held eight servers for 11 hours, or 88 server-hours, and 80 of them became lasting work. For the researcher, the result took 15 hours: 4 of waiting, 10 of work, and one that was lost to two starts and one failure.

> **Calculation.** Eleven hours of eight servers: Held: 13:00 to 24:00, 11 h × 8 servers = 88 server-hours; Work: 10 h × 8 servers = 80 server-hours, or 80 ÷ 88 = 91%; The other hour: 10 minutes first start + 30 repeated work + 10 until the failure is noticed + 10 second start

The two accounts answer different questions. The operator of the cluster is interested in the 88 server-hours, whereas the researcher is interested in the 15 hours. Here the waiting time was the largest loss for the researcher, and it does not appear in the account of the operator at all.

**To remember.** Measure a job from its submission to its result. The waiting time in the queue can be longer than everything that is lost during the run.

The same steps in Slurm and Kubernetes

Two families of schedulers are common in training, and they divide the steps of this section differently.

**Slurm** comes from scientific computing. Its unit is the job, and all servers of a job are assigned together. Its ordinary pass is strict: once a job has to wait, no later job of the same part of the cluster is started [Slurm, scheduling guide, Overview]. A second pass adds the backfill, which may not delay the expected start of any job of higher priority [Slurm, scheduling guide, Backfill Scheduling]. Meta’s research clusters use Slurm [Kokolis et al. 2024, II-A Scheduler and Storage Infrastructure Overview].

**Kubernetes** comes from internet services. Its unit is the pod, a program or a few programs that are placed together on one server. A job on 2,048 servers is then 2,048 pods, and the original scheduler places each pod individually [Google Cloud 2025, 130,000-node cluster, Kueue for advanced job queueing]. The job as a unit, its queue, and its restart are supplied by additions. With one of them, JobSet, a rule for failures can be set. If it is set, a failed part causes the whole set to be created again, so that the work continues from the last checkpoint [Introducing JobSet, How JobSet Works], and otherwise the job simply fails.

| Step                       | Slurm                                  | Kubernetes                                    |
|:---------------------------|:---------------------------------------|:----------------------------------------------|
| Request                    | a script with servers and a time limit | a description of the job, read by an addition |
| Waiting                    | queue and backfill are included        | the queue is an addition, such as Kueue       |
| Removal of a faulty server | a state of the server, such as “drain” | a mark on the server, called a taint          |

**To remember.** Slurm schedules jobs, and Kubernetes schedules pods. On Kubernetes, find out which addition treats the job as a whole.

## 2. Why a large job is hard to place

**In short.** A synchronous job runs only when it has all its servers, so they must be assigned as one group. Collecting them takes longer the larger the job is, and those that become free first stand idle until the last one arrives. Twice the servers cause twice the wait and about four times the idle time. A second difficulty is added when the job requires complete racks: if one server in a hundred is unavailable, about one in six racks of 18 servers is incomplete.

In §1 our job waited four hours for half of a cluster. The running example of Part 5 needs eight ninths of one. The same three requirements return at this size, and each becomes harder to meet: the job needs all servers together, at the same time, and in the right places.

### All servers or none

What happens if a scheduler assigns servers one by one? Consider two jobs that each need the whole cluster of 16 servers. Both are waiting when the servers become free. If the scheduler gives each free server to one of the two in turn, each job holds 8 servers in the end and waits for 8 more. Neither can start, and neither returns what it holds. This state is called a *deadlock*.

OpenAI described exactly this case for Kubernetes in 2021: with two experiments that each request the whole cluster, only half of the pods of each might be placed, and neither could make progress [OpenAI, Kubernetes at 7,500 nodes, Gang scheduling].

The remedy is the rule that Lecture 0.2 §2 introduced as gang scheduling. The scheduler searches for places for all members of the job and assigns none of them until there are enough for all. The rule prevents the deadlock, but it does not make servers free.

**To remember.** Assign the servers of a synchronous job as one group. A part of the group is of no use to the job, and it is lost to all others.

### Collecting the servers

How long does a scheduler need to collect the servers of a large job, and how much stands idle in the meantime? The size of the job in relation to the cluster determines both.

**On the small cluster.** All 16 servers are busy, and one becomes free every half hour, so that after 8 hours all of them would be free. A job with 4 servers waits 2 hours. A job with 8 servers waits 4 hours. The first server that is reserved for it stands idle for 3.5 hours, the second for 3, and the last one not at all. This gives 14 idle server-hours for the larger job and 3 for the smaller one. Twice the size causes twice the wait, and more than four times the idle time. With many servers, the average idle time approaches half of the wait, and the factor approaches four.

> **Calculation.** Collecting servers on the small cluster, one every half hour: 8 servers: wait 8 × 0.5 h = 4 h; idle 3.5 + 3 + 2.5 + 2 + 1.5 + 1 + 0.5 + 0 = 14 server-hours; 4 servers: wait 4 × 0.5 h = 2 h; idle 1.5 + 1 + 0.5 + 0 = 3 server-hours

In general, let the cluster have $M$ servers, the job $n$, and let the running jobs end evenly over the next $L$ hours. Then

$$
\text{wait} = \frac{n}{M}\,L, \qquad \text{idle server-hours} \approx \frac{n \times \text{wait}}{2} .
$$

**On the large cluster.** The job needs 2,048 of 2,304 servers. We assume that all are busy and that no running job has more than 8 hours left. The job then waits 7.1 hours, and about 7,300 server-hours pass unused. For each of its servers this is 3.6 hours. A job with 256 servers on the same cluster waits less than an hour and leaves 0.4 hours for each server unused.

> **Calculation.** Collecting 2,048 of 2,304 servers that become free evenly within 8 h: Wait: 2,048 ÷ 2,304 × 8 h = 7.1 h; Idle: 2,048 servers × 7.1 h ÷ 2 = about 7,300 server-hours; For each server of the job: 7.11 h ÷ 2 = 3.6 h

> **Calculation.** The same for 256 servers: Wait: 256 ÷ 2,304 × 8 h = 0.9 h; Idle: 256 × 0.89 h ÷ 2 = 114 server-hours, or 0.4 h for each server

How serious this is depends on the length of the job. For a job of one day, an idle time of 3.6 hours corresponds to 15% of its duration. For a pretraining run of 60 days it is 0.2%. A cluster that alternates large jobs of a day with small ones thus loses much more than one that is occupied by a single run for months.

> **Calculation.** Idle time compared with the length of the job: One day: 3.6 h ÷ 24 h = 15%; 60 days: 3.6 h ÷ 1,440 h = 0.2%

There are three ways to reduce the loss. Short time limits reduce $L$. In Meta’s research clusters, for example, no job may run for more than seven days, and jobs can be stopped after two hours to make room [Kokolis et al. 2024, II-A Scheduler and Storage Infrastructure Overview]. Backfill uses the collected servers for short jobs, as in §1. The third way is to stop running jobs (§4).

**To remember.** The wait grows with the share of the cluster that a job needs, and the idle time with the square of its size. Limit the running time of other jobs if large ones have to start often.

### Racks that must be complete

In some systems the servers of a rack form one unit. A rack of the type GB200 NVL72 contains 18 servers with four GPUs each [NVIDIA 2024, block scheduling in Slurm, NVIDIA GB200 NVL72], and direct links connect all 72 GPUs. A job that relies on these links has to be placed within one such rack [NVIDIA 2024, block scheduling in Slurm, Complexities of Scheduling Systems with multiple networks], or divide its work so that each group of GPUs that communicates much lies in one (see Lecture 4.5 §3).

A rack is complete only if none of its servers is under repair. Assume that each server is available 99% of the time. A rack of 4 is then complete 96% of the time, but a rack of 18 only 83.5%, so one rack in six has a gap. A job that insists on complete racks cannot use the others.

> **Calculation.** Chance that all servers of a rack are available: 4 servers: 0.99 multiplied 4 times = 96%; 18 servers: 0.99 multiplied 18 times = 83.5%

The alternative is to plan with 16 of the 18 servers. This gives up a ninth of every rack from the start, but two servers may then be missing. At 99% availability almost every rack qualifies.

> **Calculation.** Usable share at 99% availability: Complete racks: 83.5%; At least 16 of 18 available: 99.9% of the racks; 16 ÷ 18 = 88.9% of each; together 88.8%

| Availability of a server | Usable share with complete racks | Usable share with 16 of 18 |
|-------------------------:|---------------------------------:|---------------------------:|
|                    99.9% |                            98.2% |                      88.9% |
|                      99% |                            83.5% |                      88.8% |
|                      98% |                            69.5% |                      88.4% |
|                      95% |                            39.7% |                      83.7% |

The share with complete racks falls steeply, whereas the other one hardly changes. The two are equal at an availability of about 99.35%. These values rest on two simplifications. First, a server that the large job cannot use is counted as lost, although small jobs can use it. Second, servers are assumed to fail independently of each other. For a rack this is only partly plausible, because its servers share the power supply, the cooling, and the switches of the fast links (see Lecture 5.1 §5). Spare servers in the rack do not help if all of it fails. If half of the downtime had such causes, the two plans would be equal at an availability of about 98.7%. The value is therefore an estimate for the case of independent outages, and not a general threshold.

> **Calculation.** Break-even if half of the downtime affects whole racks: Outages of single servers: 100% − 99.35% = 0.65% of the time; As much again from outages of whole racks: 1.3%, or an availability of 98.7%

**In published runs.** If the 16,384 GPUs of our example stood in such racks and not in servers of eight, the job would need 256 racks with 64 GPUs in use in each. Three developers report this arrangement. Meta runs 64 of the 72 GPUs and keeps the other eight as spares [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc, The 72-GPU Failure Domain]. Microsoft used 64 GPUs in each rack to tolerate failures [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.8.4 Co-optimizing Performance with Model Architecture]. Reflection used 16 of 18 servers, and lets the other two run work of lower priority until they are needed [Team et al. 2026c, Section 6.3 Compute Fleet and Workload Placement, ‘6.3.3 Topology-Aware Placement and Spa…].

Availability is not the only reason. Meta names first that training is divided most efficiently into groups whose size is a power of two [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc, The 72-GPU Failure Domain]. Spare GPUs within a rack do not help if the whole rack fails. For this case Meta plans 523 racks for a run on 32,768 GPUs [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc, The 72-GPU Failure Domain], of which 512 are in use and eleven are a reserve.

> **Calculation.** Reserve of Meta’s example: In use: 32,768 GPUs ÷ 64 = 512 racks; Whole racks in reserve: 523 − 512 = 11, or 2.1%; Spare GPUs within the racks: 8 ÷ 72 = 11% of each

**To remember.** The larger a unit is that has to be complete, the less often it is. Unless almost all servers are always available, plan with a few servers fewer than the rack contains, and use the others for small jobs or as spare servers.

The formulas for collecting servers and for racks

Both results can be derived in a few lines, and the assumptions behind them can then be varied.

**Another assumption about the running jobs.** In the open text, the running jobs end evenly over $L$ hours, as with a strict time limit. Assume instead that each server becomes free after an exponentially distributed time with the mean $m$. While $M-k$ servers are still busy, the next one becomes free after $m/(M-k)$ on average. The sum over all steps gives

$$
\text{wait} = m \sum_{k=0}^{n-1} \frac{1}{M-k} \approx m \ln\frac{M}{M-n} .
$$

The idle time is $M$ times the wait minus $n\,m$. With $m = 4$ h, the same mean as before, the running example waits 8.8 hours and leaves about 12,000 server-hours idle. The result is higher because a few jobs run for a very long time, which a time limit would prevent.

> **Calculation.** Exponential remaining times with a mean of 4 h: Wait for 2,048 of 2,304 servers: 8.8 h; Idle: 2,304 × 8.78 h − 2,048 × 4 h = about 12,000 server-hours, or 5.9 h for each server

**Racks.** Let $a$ be the availability of a server. A rack of 18 is complete with the probability $a^{18}$. If a job uses $s$ of the 18 servers, the rack qualifies when at least $s$ are available, and the usable share of all servers is

$$
\frac{s}{18} \sum_{k=s}^{18} \binom{18}{k}\, a^{k} (1-a)^{18-k} .
$$

Two effects are missing. If all servers of a rack fail together, for example with their power supply, both arrangements lose the same rack. And the availability itself is rarely published. For the H100 servers of Delta, a university system of another design, 99.3% [Cui et al. 2025a, 5.4. Impact of GPU Downtime on Jobs] was estimated from GPU errors alone, which is close to the point where the two arrangements are equal.

**To remember.** A long tail of running jobs makes the wait longer than the even assumption suggests. Time limits remove this tail.

What schedulers offer for groups and racks

Both rules of this section, all servers or none and complete racks, are available in common schedulers, but not always by default. The state is that of December 2026.

- **Slurm** assigns a job as a whole. Since version 23.11 [NVIDIA 2024, block scheduling in Slurm, Topology/Block] an extension places groups of servers within one block, such as a rack. A presentation of 2026 advises groups slightly smaller than the block, such as 16 of 18 [NVIDIA 2026, GPU topology in Slurm, Prefer slightly smaller segment size].
- **Kubernetes** itself contains both functions in version 1.38, but they are switched off by default [Kubernetes v1.38, workload-aware scheduling, Workload-aware scheduling in v1.38 at a glance].
- **Additions to Kubernetes** have offered them for longer. The KAI scheduler promises that all pods of a group are placed at the same time or not at all [kai-scheduler/KAI-scheduler, Key Features]. In Kueue, placement by racks is included and switched on [Kueue, topology-aware scheduling, Topology-Aware Scheduling].

A requirement that helps at the start can prevent the repair later. If a job fills its whole rack, Kueue cannot find a replacement for a failed server within it [Kueue, topology-aware scheduling, Hot swap support, ‘Replace Node on Pod termination’].

**To remember.** Check before the first large job whether both rules are switched on, and whether a failed server can be replaced under them.

## 3. The speed of the platform itself

**In short.** Between the moment when servers are free and the first step of training, the platform needs time of its own. It has to know the state of every server, decide, and start the programs. On a cluster with many short jobs the store of this state can become the slowest part. For very large jobs, the start of the programs can take 10 minutes or longer in one published system.

In §1 the job began with its 10 minutes of start-up as soon as enough servers were free. This assumes that the scheduler decides at once. It has to know at every moment which servers are free, faulty, or assigned. On a cluster where jobs start and end all the time, thousands of such entries change every minute, and every decision reads them.

**A slow decision.** Poolside described such a case for a cluster with jobs from one server up to the order of 10,000 GPUs [Abadji et al. 2026, Section 2.1 Factory Principles, ‘Custom Workload Scheduler’]. Its first scheduler read the state of the cluster from etcd, the database in which Kubernetes keeps it. Under many changes, the delays of this database increased the time for a placement to tens of minutes [Abadji et al. 2026, Section 2.1 Factory Principles, ‘Custom Workload Scheduler’]. The company then wrote its own scheduler, which reads from a separate copy of the state, and placement now takes less than a minute [Abadji et al. 2026, Section 2.1 Factory Principles, ‘Custom Workload Scheduler’]. Two further changes were made at the same time, so the gain cannot be attributed to the copy alone.

**A slow start.** After the decision the programs have to be started on every server. In MAST, the scheduler of Meta, this step takes 150 seconds in the median and 449 seconds at the 99th percentile. For very large language models, the whole process can take 10 minutes or longer [Choudhury et al. 2024 (MAST), Section 5.5 Scheduling Latency]. The median says little about very large jobs, since half of the GPU jobs there use 16 GPUs or fewer [Choudhury et al. 2024 (MAST), Section 5.1 ML TrainingWorkload Statistics].

For a run of months, a single start of 10 minutes is irrelevant. It is not irrelevant if it is repeated at each of several interruptions a day. Lecture 5.3 §4 therefore describes how a restart avoids most of this work.

**To remember.** Measure the time from the moment when enough servers are free to the first step of training, and measure it at full size. A test with a few servers shows neither a slow store nor a slow start.

A test with 130,000 servers

The limit of the state store has been moved by replacing it. In 2025 Google tested its managed Kubernetes with 130,000 servers, twice the officially supported number [Google Cloud 2025, 130,000-node cluster, How Google Does It: Building the largest known Kubernetes cluster, with 130,000 nodes, ‘M…].

The state was kept in a store based on the company’s own database Spanner [Google Cloud 2025, 130,000-node cluster, An optimized distributed storage backend]. An empty cluster needed 3 minutes and 40 seconds to reach 130,000 pods [Google Cloud 2025, 130,000-node cluster, Demonstrating GKE’s scalability across dimensions]. The pods stood in for a training job. The test therefore shows that so many programs can be placed, and not how long a real training program of this size would need to start. It was carried out by the vendor on its own product, in an experimental mode.

**To remember.** A record for the number of placed programs is not a record for a training job, whose processes still have to find each other and load their state.

## 4. Sharing a cluster

**In short.** Teams that share a cluster receive shares of it, and unused servers are lent to others. Whoever borrows must be prepared to give the servers back. A job that is stopped loses the work since its last checkpoint, unless it is warned and can save first. A scheduler that cannot warn should therefore compare how much work each candidate would lose. No order of the queue is best for all jobs, and a priority that costs nothing can lose its meaning.

The queue in §1 was served in the order of arrival. In a laboratory, several teams submit jobs at the same time, and some of the work is more urgent than the rest. The platform needs rules for who comes first, and for what happens to those who are already running.

### Shares and borrowed servers

A team usually receives a *quota*, a share of the cluster that it may use. If quotas were hard limits, servers would stand idle whenever a team needs less than its share. Published platforms therefore lend them. At OpenAI, jobs of low priority could use the servers of other teams [OpenAI, Kubernetes at 7,500 nodes, Team taints]. At Meta, a team that has used up its quota can still submit jobs at the lowest priority, which are stopped when a more important one arrives [Choudhury et al. 2024 (MAST), Section 2 Background of ML Training at Meta]. Servers can also be lent between inference and training, as in the example of DeepSeek in Lecture 7.6 §1.

To stop a running job in favour of another is called *preemption*. The stopped job returns to the queue and continues later. On such a platform this is a normal event and not an exception: at Meta, a job was stopped once on average [Choudhury et al. 2024 (MAST), Section 5.1 ML TrainingWorkload Statistics]. The borrowed servers also explain why an allocation rate near 100% is possible. It says that all gaps are filled, and nothing about the value of the work that fills them.

**To remember.** Lend unused servers, and make clear that they can be taken back. A job that runs on borrowed servers has to save checkpoints from its first hour on.

### The price of a preemption

Return to the small cluster at 17:40, and assume that no server has failed. An urgent job arrives that needs eight servers. Two are free, so other jobs have to make room. If our job is stopped without a warning, it loses the 30 minutes since its last checkpoint, as in a failure. If it is warned, it saves first and loses almost nothing. In both cases it needs another start-up later.

How much a job loses in the long run depends on two times: how often it is stopped, and how often it saves. The table shows the share of its server-hours that becomes lasting work. We assume 10 minutes for each start and 1 minute for each checkpoint.

| Checkpoint every | Stopped every 2 h, no warning | Stopped every 2 h, warned | Stopped once a day, no warning | Stopped once a day, warned |
|:-----------------|------------------------------:|--------------------------:|-------------------------------:|---------------------------:|
| 15 min           |                           81% |                       84% |                            92% |                        93% |
| 2 h              |                           53% |                       90% |                            94% |                        98% |
| 8 h              |                            7% |                       91% |                            84% |                        99% |

Without a warning, a job that saves rarely and is stopped often hardly advances at all. With one, the interval between checkpoints has almost no influence on the loss through preemption. It still has to be chosen for failures, which come without a warning (see Lecture 5.2 §2).

Two published platforms give the warning. DeepSeek’s requires every job to accept a signal, save a checkpoint, report this, and continue later [An et al. 2024b, VI-C HAI Platform: a Time-Sharing Scheduling Platform]. MAST also saves a checkpoint before it stops a job [Choudhury et al. 2024 (MAST), Section 2 Background of ML Training at Meta], and the urgent job has to wait until this is finished [Choudhury et al. 2024 (MAST), Section 5.5 Scheduling Latency]. We found no published measurement of the gain.

**To remember.** Warn a job before it is stopped and give it time to save. Without a warning, only frequent checkpoints limit the loss.

The formula behind the table

The table follows from one assumption: a job is equally likely to be stopped at every moment, so that its running times are exponentially distributed.

Let $T$ be the mean running time between two stops, $\tau$ the time between checkpoints, $c$ the time that a checkpoint takes, and $r$ the time for a start. A run survives its start and $k$ complete intervals with the probability $e^{-(r+k\tau)/T}$, and each complete interval adds $\tau - c$ of work. The sum over all $k$, divided by $T$, gives the share without a warning:

$$
e^{-r/T}\; \frac{\tau - c}{T\,(e^{\tau/T} - 1)} .
$$

With a warning, the work since the last checkpoint is kept, and one final checkpoint is added. If all losses are small, the share is about

$$
1 - \frac{c}{\tau} - \frac{r + c}{T} .
$$

For an interval $\tau$ that is much longer than $T$, the first share approaches zero. The job is then nearly always stopped before it has saved anything.

**To remember.** A job makes no progress if it is usually stopped before its first checkpoint. Compare the two times before you submit it to a queue in which it can be stopped.

### Which job to stop

To free a certain number of servers, a scheduler can stop one large job or several small ones. Intuition suggests sparing the large one. The comparison of the lost work can lead to the opposite result.

For the urgent job at 17:40, two choices are available. The scheduler can stop our job with its 8 servers, which last saved 30 minutes ago. Or it can stop job D with 4 servers and job E with 2, which together with the two free servers are sufficient as well. We assume that D last saved 40 minutes ago, and that E has not saved anything since its start at 15:00. Stopping our job without a warning loses 4 server-hours, and stopping D and E loses 8.

> **Calculation.** Work lost at 17:40, in server-hours: Our job: 8 servers × 30 minutes = 4; Jobs D and E: 4 × 40 minutes + 2 × 160 minutes = 8

The size of a job alone is thus a poor criterion. Without a warning, the loss is mainly the number of servers multiplied by the time since the last checkpoint.

With a warning, the choice in this example is reversed. All candidates save before they stop, so the time since the last checkpoint no longer matters. What remains is the new start-up of 10 minutes, which occupies every server of a stopped job. This is 80 server-minutes for our job with its 8 servers, and 60 for D and E with 6 servers together. It is then better to stop D and E. If all jobs need the same time for a start, a warned job costs in proportion to its size, and the scheduler should stop as few servers as possible.

The rule for the first case is used in practice. Alibaba’s scheduler for borrowed GPUs calculates the product of GPUs and time since the last checkpoint [Heterogeneity at Hyperscale: Characterization and Scheduling, Section 4.2 Addressing Resource Underutilization] for each borrowed job. On every server it adds the cheapest of them until enough GPUs would be free, and it stops the selected jobs where this sum is smallest. In the company’s own comparison, the completion time of the borrowed jobs fell by 24%, and the urgent ones were not affected [Heterogeneity at Hyperscale: Characterization and Scheduling, Section 4.2 Addressing Resource Underutilization]. The authors attribute the gain to this rule [Heterogeneity at Hyperscale: Characterization and Scheduling, Section 4.2 Addressing Resource Underutilization]. The other scheduler in the comparison, however, chose at random and also lacked two functions for the placement of jobs, so the rule alone may explain less than the 24%.

A second consideration concerns synchronous jobs. If a job loses a single server, all of it stops. To take one server from each of ten jobs therefore stops all ten.

**To remember.** If jobs cannot be warned, stop those with the smallest product of servers and time since the last checkpoint. If they can, stop as few servers as possible. In both cases, free the servers of whole jobs.

### Four rules for the same queue

Figure 2 applies four rules to the same invented queue on 48 servers: strict order, backfill, backfill with preemption for large jobs, and the assignment of single servers as in §2. We ran it for 1,000 random queues, in which the jobs ask for slightly more than the cluster can deliver.

**Figure 2.** Which job holds which server over 72 hours. With backfill, small jobs fill the gaps that a strict order would leave. *Try:* select workload 6, which we picked because backfill delays the first large job (A) in it by almost three hours. Then select “server by server” and compare the assigned time with the lasting work. *Simplified:* no server fails, the place of a job does not affect its speed, and jobs are stopped without a warning. The queues are invented, so the percentages describe no real cluster.

| Rule                    | Assigned | Lasting work | Wait of the first large job | Wait of small jobs |
|:------------------------|---------:|-------------:|----------------------------:|-------------------:|
| Strict order            |      83% |          80% |                       3.4 h |             15.7 h |
| Backfill                |      90% |          87% |                       4.0 h |              7.4 h |
| Backfill and preemption |      91% |          87% |                        none |              8.2 h |
| Server by server        |      93% |          25% |          often never starts |             23.9 h |

The values are medians. Backfill raises the lasting work and halves the wait of small jobs, but the first large job waits somewhat longer, although the rule promises not to delay it. The promise concerns the *expected* start. In our queues every time limit is too long, by 10 to 70%, so servers become free earlier than expected, and a small job that has just started may hold them. Preemption removes this wait and transfers it to other jobs. The last rule has the highest allocation rate of all and by far the least lasting work.

**To remember.** No rule is best for all jobs. State whose wait a rule shortens, and judge it by lasting work and not by assigned servers.

How the simulation works

The result of a simulation depends on its rules and its queue, so both are listed here.

- **Queue.** The cluster is empty at the start. Small jobs (1 to 4 servers, 1 to 8 h) arrive every 30 minutes on average, medium jobs (8 or 16 servers, 3 to 12 h) every 4.5 h. Two large jobs with 32 servers and 12 h arrive between hours 10 and 19. The work that arrives in 72 hours is 110% of what the cluster can deliver, on average.
- **Costs.** Every start takes 10 minutes and every checkpoint 1 minute. All jobs save every 2 h. The time limits exceed the work by 10 to 70%.
- **Order.** Large jobs come first, then the order of arrival counts. Only the first waiting job has a reservation. A large job may stop small and medium jobs, first those with the least work since the last checkpoint, without regard to their size.
- **Server by server.** Whenever a job arrives or ends, the free servers are given singly to the waiting jobs, one to each in turn. A job keeps its servers until it has all of them.

Backfill delays the first large job in 635 of 1,000 queues. With exact time limits it does so in only 89. The second large job waits about 10 hours even with preemption, because it cannot stop the first one.

The load matters as much as the rule. If half as many small jobs arrive, the load falls to 87%, and backfill delays the first large job in 332 queues instead of 635.

**To remember.** Most of the delay by backfill in this model is caused by wrong time limits, and it decreases when the cluster is less loaded.

### When the highest priority costs nothing

A priority orders jobs only if it is scarce. The research institute Ai2, which shares clusters of 88 to 1,024 GPUs [Ai2 2026, GPU scheduling, Overcommitting] among about 150 researchers, reported in 2026 what happened without this condition. In the end all jobs that received GPUs had the priority HIGH, and jobs with a lower one received none [Ai2 2026, GPU scheduling, Overcommitting]. Some users also occupied GPUs with jobs that did nothing [Ai2 2026, GPU scheduling, Overcommitting], because they could not obtain them fast enough when they needed them.

Since then a priority only orders the jobs within a team. Between teams, two rules apply. Each team receives a share of the GPU time, and whoever has used less than the share in the last seven days [Ai2 2026, GPU scheduling, Fair-share] comes first. Each job states a minimum running time of at most 8 hours [Ai2 2026, GPU scheduling, Simulations], during which it is protected. Afterwards it may be stopped.

The allocation rate was 98% before and after [Ai2 2026, GPU scheduling, Results], whereas the median wait on the largest H100 cluster fell from 5 minutes to 24 seconds [Ai2 2026, GPU scheduling, Results]. This is the institute’s own comparison of two periods, so other changes may have contributed. Not all users benefited. Interactive sessions [Ai2 2026, GPU scheduling, Challenges], which could be held for up to a week before, could now be stopped after 8 hours and lost their state. The institute also names a possible disadvantage that it was still examining: protected jobs may leave the free GPUs scattered, so that the largest jobs wait longer [Ai2 2026, GPU scheduling, Challenges].

**To remember.** Charge every protected hour to the share of a team. If the highest priority costs nothing, all jobs may claim it, as at Ai2, and it no longer orders the queue.

## 5. Storage for a whole cluster

**In short.** Text for training is read slowly, media are read fast, and checkpoints are written in short bursts. The bursts determine the storage system, because they can exceed its average load many times. When several jobs share a store, their bursts can coincide.

The storage system is the second component that all jobs share. Lecture 0.2 §5 and §6 treated it from the side of a single object: how a checkpoint travels to its reader, and what a restart asks of the store when every server reads at the same moment. Lecture 5.2 §4 treated the writing of one checkpoint. For a platform the question is how fast a store must be for all jobs together.

### Three loads

A training job places three loads on the store, and they differ by orders of magnitude.

**Reading the training data.** The running example processes about 2.7 million tokens per second. At 4 bytes for each token, the whole job reads 11 MB per second, which a single disk can deliver. Images and video are different. If each GPU consumes 100 MB of stored media per second, which is an assumed high value, the job reads 1.6 TB per second.

> **Calculation.** Reading text for the running example: Tokens: 16.8 million for each step of 6.2 s = 2.7 million a second; With 4 bytes for each token: 11 MB a second for the whole job

> **Calculation.** Reading media at an assumed 100 MB a second for each GPU: 16,384 × 100 MB = 1.6 TB a second; Compared with text: 1.6 TB ÷ 11 MB = about 150,000 times

**Writing checkpoints.** The training state of a large model has several terabytes, and all servers write their parts at the same moment. Between two checkpoints, the job writes nothing.

**Reading a checkpoint at a restart.** Here all servers read at once and wait for the slowest. If each of them fetches its own copy from the store, the load is many times the size of the checkpoint. If one copy is read and passed on, it is one checkpoint (see Lecture 0.2 §6).

**To remember.** Estimate the three loads separately. For a text model, the checkpoints and the restarts determine the storage system, and not the training data.

### The peak decides

How different are the average and the peak? Assume that ten jobs share a store that can write 100 GB per second. Each saves a checkpoint of 1 TB every 30 minutes. On average the store receives less than 6 GB per second, and it seems to be almost unused. A single checkpoint takes 10 seconds. If all ten jobs save at the same moment, however, each waits up to 100 seconds.

> **Calculation.** Ten jobs with one store: Average: 10 × 1 TB in 30 minutes = 5.6 GB a second, 6% of the store; One checkpoint alone: 1 TB ÷ 100 GB/s = 10 s; Ten at once: 10 TB ÷ 100 GB/s = 100 s

A published example has the same shape. DeepSeek showed one day of a store with 240 servers, during post-training and evaluation jobs [deepseek-ai/3FS, 1. Cluster-scale bandwidth]. Checkpoints were written every 20 minutes at about 3 TiB per second for about 6 seconds [deepseek-ai/3FS, 1. Cluster-scale bandwidth] (a TiB is about 1.1 TB). The average of these checkpoint writes alone is 200 times lower than their peak. A store that was chosen by this average would need the full 20 minutes for each checkpoint. Other jobs wrote as well. With them, the store received 0.25 TiB per second on average and 3.23 at the peak [deepseek-ai/3FS, 1. Cluster-scale bandwidth], a factor of about 13.

> **Calculation.** Checkpoints on DeepSeek’s store: Each burst: 3 TiB a second × 6 s = 18 TiB; Average: 18 TiB ÷ 1,200 s = 0.015 TiB a second; Peak ÷ average: 3 ÷ 0.015 = 200

The remedy need not be a faster store. A job that saves in the background can spread its writing over minutes, if a failure in this time does not cost too much (see Lecture 5.2 §3). Jobs can also save at different moments, which the platform can arrange and a single job cannot.

**To remember.** Size a store for the largest burst that must not wait, and not for the average. Before you buy a faster one, spread the bursts of different jobs in time.

When the network cards of the servers are the limit

The time for a transfer has two possible limits, the store and the network cards of the servers that use it.

The slower of the two decides, as the authors of AITurbo, a storage system at Huawei, state for reading and writing [Hao et al. 2026 (AITurbo), trim = 0.25cm YY.Ycm XX.Xcm 0.25cm, cli 3.1 Design rational and challenges]. They give 100 Gb per second for each server [Hao et al. 2026 (AITurbo), Section 2.1 The hardware setup for AI jobs on the cloud] as an example for the cards. This is 12.5 GB per second. A store that delivers 2 TB per second, the continuous rate of the one used for Llama 3 [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’], serves up to 160 such servers at their full rate. A job with fewer servers is limited by its cards, and a faster store would not help it. A larger job is limited by the store.

The same limit exists at the entrance of a cluster. Imbue had one shared connection of about 10 Gb per second to the outside [Imbue 2024, ¶103], and built a store inside the cluster that keeps three copies of each file [Imbue 2024, ¶104].

**To remember.** Compare the rate of the store with the number of servers times the rate of their cards. Only the smaller of the two is worth improving.

#### Price, separate networks, and benchmarks (research level)

Three further points matter when a store is purchased or compared.

**Price.** A store is sometimes bought for its speed and not for its size. Meta reported in 2023, for recommendation models with their data on hard disks, that it had to provide an order of magnitude more disk space than the data needed [Zhao et al. 2023 (Tectonic-Shift), Section 1 Introduction] in order to reach the reading rate.

**Networks.** At Meta, data and checkpoints use another network than the training itself [Gangidi et al. 2024 (Meta RoCE), Section 3.2 The Network]. The servers of AITurbo have a separate network for storage too, but the system also moves stored data over the network of the accelerators [Hao et al. 2026 (AITurbo), Abstract], because this network is much faster. Its published tests used up to 64 accelerators [Hao et al. 2026 (AITurbo), Section 5 Evaluation], so they do not show how the shared traffic affects a job on thousands.

**Benchmarks.** The public benchmark MLPerf Storage includes the writing and reading of checkpoints since 2025. Its result is the time of the slowest process and not an average [MLCommons 2025, MLPerf Storage v2.0, Interpreting the Results]. This suits a synchronous job, which waits for its slowest member.

**To remember.** Compare stores by the time of the slowest process at the planned size, because this is what a training job waits for.

## 6. Acceptance of a new cluster

**In short.** In two published clusters, about one new server in ten was faulty. A cluster is therefore tested before jobs depend on it, first each part alone and then larger and larger groups, because some faults appear only when many parts work at the same time. The result has to reach the scheduler automatically, so that no job receives a server that has not passed.

In §1 the scheduler treated every free server as a working one. This is justified only if somebody has tested it. The buyer’s decision to take over servers from the supplier and to open them to jobs is called *acceptance*. The same tests are used later for servers that return from repair.

### New servers are often faulty

How often is new hardware faulty? We found a count for two installations. At Imbue, about 10% of the servers did not start [Imbue 2024, ¶25] when 511 servers with H100 GPUs were installed, mostly because of cables, power supplies, and missing parts. In Microsoft’s cloud, a set of tests called SuperBench rejected 10.36% of the servers [Xiong et al. 2024 (SuperBench), Section 5.4 Deployment in Cloud], of which there were more than 3,000 with A100 GPUs, during the installation.

The two values cannot confirm each other. The first counts servers that did not start at all. The second counts servers on which a test failed or gave a result outside the expected range. A cluster can have both kinds. Imbue calls its share typical of large clusters [Imbue 2024, ¶25], but names no others. The share for another type of server, supplier, or test can therefore be quite different.

Improvement takes time. On Delta, a university system, the average time between critical GPU errors in the whole system rose from 0.15 hours before the operation [Cui et al. 2025a, 4.1. Error Statistics and Result Highlights] to 1.4 hours in operation, after tests, replacements, and corrections of the software together.

**To remember.** Plan time for tests and repairs before the first large job. About one faulty server in ten was found in two installations. This is no general rate, but it can serve as a first assumption until your own count is known.

### From one part to the whole

Why is it not sufficient to test every server and then to begin? Because a server that works alone can fail in company. Tests therefore proceed in steps, and each step loads something that the one before left idle.

| Step              | What is tested                                         | A fault that shows here                                    |
|:------------------|:-------------------------------------------------------|:-----------------------------------------------------------|
| 1\. Inventory     | all parts are present, all links have their full width | a missing network card                                     |
| 2\. One GPU       | every byte of memory, matrix products at full load     | a faulty memory cell                                       |
| 3\. One server    | all GPUs, links, CPU, and disks together               | a GPU that is slow only while it computes and communicates |
| 4\. A few servers | network cards, cables, the nearest switch              | a card that is too slow                                    |
| 5\. One rack      | the fast links between its servers                     | one bad server that slows the rack                         |
| 6\. All links     | full traffic through every port at the same time       | a port that fails only under load                          |
| 7\. Whole cluster | the planned job, with a checkpoint saved and loaded    | a store that is too slow for all servers                   |

The table is assembled from several sources and is the common part of their procedures. Three published cases show why the later steps are necessary.

**Computing and communicating at once.** Some of Microsoft’s A100 servers were slow only when both happened at the same time [Xiong et al. 2024 (SuperBench), Section 2.1 Massive Incidents in AI Infrastructure]. A test of matrix products and a test of communication each gave normal results.

**All links.** At Imbue the uppermost level of the network had been designed as eight separate networks [Imbue 2024, ¶33] by mistake. Every server was in order. Many ports also failed only while they were in use [Imbue 2024, ¶35], so the team wrote a program that sent data through all ports at the same time [Imbue 2024, ¶38].

**The whole cluster.** On a cluster of 63 servers, a storage problem appeared with 60 servers and not in tests with two to four [Kang et al. 2026a, Abstract].

Figure 3 shows for nine faults which steps can reveal them.

**Figure 3.** Which step of the acceptance can show a given fault? A missing network card is found by counting the parts. *Try:* select “Slow only when it computes and communicates”. Only the test of one server under both loads shows it directly, whereas the later ones show no more than a slow job. Then select the last fault, which no step excludes. *Simplified:* each step stands for the tests named in it. The assignment is our reading of the sources, not a measurement.

The order of the steps also saves work. A fault is easy to locate as long as few parts are involved. If a large test fails without naming a server, the search has to go back to groups. Imbue describes a method for 48 servers: first six groups of eight are tested, and then eight groups of six that cut across them [Imbue 2024, ¶109]. If exactly one group fails each time, as was often the case, the server that belongs to both is the suspect. Fourteen small tests thus replace a search among 48 servers. A fault that needs more than eight servers to appear is not found in this way.

**To remember.** Test from the smallest part to the whole cluster, and repair the faults of each step before the next one begins. The planned job at full size is a test that no smaller one replaces.

### From the test to the scheduler

A test protects a job only if its result reaches the scheduler. OpenAI solved this by reversing the usual state. A new server joins the cluster with a mark that keeps ordinary jobs away [OpenAI, Kubernetes at 7,500 nodes, Active GPU tests], and the test itself removes the mark when it has succeeded [OpenAI, Kubernetes at 7,500 nodes, Active GPU tests]. An untested server is thus closed by default, and nobody has to remember to close it.

The server that failed at 17:40 in §1 takes the same path. It leaves the set of servers that can be assigned, is repaired, and returns only after a test. At Reflection a repaired or new server has to pass a test of 2 to 2.5 hours [Team et al. 2026c, Section 6.7 Fault Recovery, ‘Certification and Acceptance Testing’]. On our small cluster it could therefore not return before the evening, even if the repair took no time.

Servers also develop faults later. DeepSeek repeats its tests every week [An et al. 2024b, VII-B Validator], and Lecture 5.1 §7 describes the checks between and during jobs.

**To remember.** Close every server by default, and let only a passed test open it. This holds for new servers and for repaired ones.

The steps as a runbook, with published durations and pass marks

The table adds what sources state about duration and pass marks. Most of the pass marks come from the guides of two engineers, Kisnah and Bekman, who write from their own practice. The assignment to the steps is ours.

| Step              | Published duration                                                                                                                                                                                                                        | Published pass mark                                                                                                                                                                                                                                                                                          |
|:------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1\. Inventory     | none                                                                                                                                                                                                                                      | exactly the defined number of GPUs and cards [Kisnah 2026, GPU burn-in guide, Ship It: Acceptance Criteria, Gates, and the Rack as a Unit]                                                                                                                                                                   |
| 2\. One GPU       | NVIDIA’s diagnostic for 8 GPUs: at most 35 minutes at level 3 [Kisnah 2026, GPU burn-in guide, Node Level: DCGM and the AMD Equivalents] and 2.25 h at level 4 [Kisnah 2026, GPU burn-in guide, Node Level: DCGM and the AMD Equivalents] | no test failed or unexpectedly skipped, no reduced clock under load [Kisnah 2026, GPU burn-in guide, Ship It: Acceptance Criteria, Gates, and the Rack as a Unit]; a GPU is slow if it is more than 5% below the median of its server in three passes [Bekman, evaluate-cluster, GPU performance benchmarks] |
| 3\. One server    | up to a program of AMD named for 24 h [Kisnah 2026, GPU burn-in guide, Plain compute stress, ten minutes]                                                                                                                                 | all-reduce within a few percent of the expected rate [Kisnah 2026, GPU burn-in guide, Ship It: Acceptance Criteria, Gates, and the Rack as a Unit]                                                                                                                                                           |
| 4\. A few servers | about 15 minutes [Imbue 2024, ¶61] for writes over each card                                                                                                                                                                              | a card 5% below the median is measured again [Bekman, evaluate-cluster, Slow links]                                                                                                                                                                                                                          |
| 5\. One rack      | none                                                                                                                                                                                                                                      | none with a number                                                                                                                                                                                                                                                                                           |
| 6\. All links     | none                                                                                                                                                                                                                                      | no link drops out, no growth of errors [Kisnah 2026, GPU burn-in guide, Ship It: Acceptance Criteria, Gates, and the Rack as a Unit]                                                                                                                                                                         |
| 7\. Whole cluster | none                                                                                                                                                                                                                                      | the agreed hours without interruption, checkpoints written and restored [Kisnah 2026, GPU burn-in guide, Ship It: Acceptance Criteria, Gates, and the Rack as a Unit] (see §7 for the limits of this rule)                                                                                                   |

Sources: Kisnah (Kisnah 2026, GPU burn-in guide), Bekman (Bekman, evaluate-cluster), and Imbue (Imbue 2024).

**To remember.** Agree with the supplier on the tests, their duration, and the pass marks by name and number, because the published ones cover only a part of the steps.

## 7. Faulty servers after the tests

**In short.** No test finds every faulty server. If we assume that one new server in ten is defective and that the tests find nine of ten of these, a job on 2,048 servers still begins with about 23 defective ones. If a defect takes 100 hours on average to show, most of those that crash do so in the first week. Those that are only slow can cost more, because nothing reports them. How long a test must run depends on how long a defect takes to show, and this time is seldom known.

A cluster that has passed all steps of §6 still contains some defective servers. A plan needs an estimate of their number and of what they cause. We call them the *remaining* defective servers, and the interruptions that they cause the *additional* ones, in contrast to the *usual* ones that a job of this size has anyway.

### How many remain

Take 1,000 new servers. We assume that 10% are defective, that the tests find 90% of these, and that they reject 1% of the sound ones by mistake. We know of no measurement of these three shares. The counts in §6 have the same order of magnitude as the first, but they contain only servers that were found, and a server that does not start cannot pass a test. Of the 100 defective servers, 90 are found and 10 pass. Of the 900 sound ones, 9 are rejected and 891 pass. Among the 901 accepted servers, 10 are therefore defective, or 1.1%.

> **Calculation.** 1,000 new servers through a test: Defective: 10% = 100; found: 90% of them = 90; missed: 10; Sound: 900; rejected by mistake: 1% = 9; accepted: 891; Accepted in all: 901, of which 10 are defective = 1.1%

A job on 2,048 servers from this cluster contains about 23 defective ones. With tests that find only half of the defects it would be 109, and with tests that find 99% it would be 2. A job on a single server hardly notices the difference between these tests, whereas the large job depends on it.

> **Calculation.** The same shares for the running example: 2,048 servers × 1.11% = 23

What do the 23 servers cause? Assume that each of them stops the job once, after 100 hours of load on average and with the same chance in every hour, and is then replaced by a sound one. On the first day they cause about 5 additional interruptions beside the usual 8, and in the first week 18 beside the usual 54. The usual rate is that of Llama 3 (see Lecture 5.1 §1). Its cluster may have contained defective servers as well. The usual interruptions then already include a part of the additional ones, and the sum counts this part twice. It is therefore an upper estimate. The error is at most 5 of 13 interruptions on the first day, and at most 18 of 73 in the first week. At 12.5 minutes for each interruption, as in Lecture 5.1 §1, the additional ones cost about an hour on the first day.

> **Calculation.** Interruptions by the remaining defective servers, 100 h until a defect shows: First day: 22.7 × (1 − e^(−24 ÷ 100)) = 4.9, beside 7.7 at the usual rate; First week: 22.7 × (1 − e^(−168 ÷ 100)) = 18.5, beside 54

**Figure 4.** Expected interruptions of a job on 2,048 servers in its first two weeks. The upper band is caused by defective servers that passed the tests, and most of it arises in the first week. *Try:* reduce the share of defective servers that the tests find from 90% to 50%. Then change how long a defect takes to show: with 1,000 hours, the same servers disturb the job for weeks. *Simplified:* a defect stops the job once and never slows it, the server is replaced at once by a sound one, and servers fail independently. The lower band is Llama 3’s rate and may already contain some interruptions of the upper one. All shares are assumptions.

**To remember.** Estimate the remaining defective servers as new servers tested × defective share × share that the tests miss, and state which of the shares are assumed. If defects show within days under load, expect more interruptions of a large job in the first week than later.

### Slow servers

A server that crashes is found soon, because the job stops. A server that is only slow stops nothing, and in a synchronous job all others wait for it at every step. Bekman, an engineer who maintains a public handbook on training, describes a GPU that slowed a training step by 3 to 5% for a part of the time, although it looked normal in a test of its peak speed [Bekman, evaluate-cluster, Find underperforming GPUs]. It also passed NVIDIA’s diagnostic [Bekman, evaluate-cluster, Find underperforming GPUs].

Assume that one such server slows the running example by 4% all the time. In a week this costs 6.7 hours of the whole job, more than the 18 additional interruptions of the same week, which cost 3.9 hours. If one server in 1,000 is of this kind, a job on 2,048 servers is free of them with a probability of only 13%.

> **Calculation.** A slow server and the crashes of a week: 4% of 168 h = 6.7 h; 18.5 crashes × 12.5 minutes = 3.9 h

> **Calculation.** Chance that a job contains no slow server, one in 1,000: 2,048 servers: 0.999 multiplied 2,048 times = 13%; 8 servers: 0.999 multiplied 8 times = 99%

An acceptance should thus measure speed as well as errors, with a load that resembles training. Each server is compared with its neighbours and with the value of the data sheet, because a comparison with neighbours alone would accept 32 GPUs that are all 20% too slow [Bekman, evaluate-cluster, Find underperforming GPUs].

**To remember.** Measure the speed of every server under a load like the training. One slow server can cost a large job more than many interruptions.

### How long to test

A part of the acceptance is the burn-in: new hardware runs under heavy load for hours or days, so that what fails early fails before a job depends on it. How long is sufficient? If a defect needs 100 hours of load on average to show, again with the same chance in every hour, one day of burn-in finds 21% of such defects, three days 51%, and ten days 91%. For a defect that shows within minutes, an hour is enough. For one that needs months, no burn-in helps.

> **Calculation.** Share of the defects that show, if they need 100 h on average: With the same chance in every hour: 1 − e^(−hours ÷ 100); 1 day: 21%; 3 days: 51%; 10 days: 91%

To wait for defects is therefore an expensive method. A test finds more if it provokes the defects, with a higher load or with the pattern that triggers them, or if it measures an early sign, such as a growing number of corrected memory errors.

The 21% do not contradict the 90% that we assumed at the beginning of this section. The 21% are the share that one day of *waiting* finds, whereas the 90% are the share that *all* steps of §6 are assumed to find together. With one day of burn-in, most of the 90% thus have to come from the other tests, such as counting, measuring speed, and comparing with other servers. If defects showed only under load, after 100 hours on average, and in no other way, 90% would need almost ten days.

Kisnah states that there is no magic number of hours [Kisnah 2026, GPU burn-in guide, Golden settings snapshot, AMD], and adds that a repair restarts the clock: a test that fails after 20 hours, has a server replaced, and then runs for two hours is a test of two hours [Kisnah 2026, GPU burn-in guide, Golden settings snapshot, AMD]. This is reasonable for a single server or a small group. It cannot be applied to a whole large cluster. At the usual rate, even a sound cluster of 2,048 servers runs for 24 hours without an interruption with a probability of 0.04%. Whoever demands this will almost never accept the cluster. We therefore propose to compare the number of interruptions of the whole cluster with a planned rate. Kisnah’s guide makes no such distinction and requires for its long load test the agreed hours without interruption [Kisnah 2026, GPU burn-in guide, Ship It: Acceptance Criteria, Gates, and the Rack as a Unit].

> **Calculation.** Chance of 24 hours without an interruption at Llama 3’s rate: Expected in 24 h: 7.74; chance of none: e^(−7.74) = 0.04%

**To remember.** Choose tests that provoke defects, and do not rely on a number of hours alone. Our proposal is to demand a run without interruption from single servers, and a planned rate from the whole cluster. Kisnah’s guide demands uninterrupted hours in general.

A rule for accepting a whole cluster

A rule for the whole cluster needs a limit for the number of interruptions and a fixed end. The following one is our own proposal.

The planned job first runs for three days, in which bad servers are exchanged. Then a period of 72 hours is judged. If it fails, a second period follows, and it is the last of this trial. [proposed view of the module's authors] The cluster is accepted if four conditions are met.

1.  At most 23 interruptions are caused by hardware or have no established cause. At Llama 3’s rate, about 20 of them are expected in 72 hours, if software faults are not counted.
2.  A server that stopped the job twice with the same symptom has left it. The symptom matters, because two interruptions of one server are weak evidence by themselves (see Lecture 5.1 §7). In six days, chance alone produces such a pair in about four of ten trials. [Calculation: Two interruptions of one server by chance: Six days at the usual rate: 7.7 × 6 = 46 interruptions; Pairs on one of 2,048 servers: 46 × 46 ÷ 2 ÷ 2,048 = 0.52; Chance of at least one: 1 − e^(−0.52) = 40%]
3.  Every restart from a checkpoint succeeded, including one that was made on purpose.
4.  The time for each step is within the planned limit, because slow servers cause no interruption.

How reliable is the first condition? The table gives the chance of acceptance, if interruptions are independent and conditions 2 to 4 are met.

| Usual rate of this cluster ÷ planned rate | No defective server at the start | 23 defective servers at the start |
|------------------------------------------:|---------------------------------:|----------------------------------:|
|                                         1 |                              95% |                               71% |
|                                      1.25 |                              62% |                               27% |
|                                       1.5 |                              21% |                                6% |
|                                         2 |                             0.5% |                              0.1% |

**What the rule detects.** A cluster with the planned rate is rarely rejected, and one with twice this rate is almost never accepted. In between, chance decides.

**What it does not detect.** A cluster that begins the trial with 23 defective servers is still accepted in 71% of the cases. (These 23 are the estimate of this section and equal the limit of 23 interruptions only by chance.) Many of the defective servers fail in the first three days, which are not judged, and the others add only about 6 interruptions to the 20 expected in the first period.

**What follows for its use.** The rule can support the decision that a cluster is ready for a large job. It is no proof that its servers are sound, and it does not replace the tests of single servers in §6. We therefore recommend that the supplier’s obligation to repair does not end with this trial, and that the record of each server is continued in service.

**Repetition.** The uncertainty is that of a small count (see Lecture 5.1 §2), and only a longer period reduces it. After two failed periods, the next trial should require a named repair, because every further trial is also a further chance.

**To remember.** Agree beforehand on the limit, the period, and the number of trials. A cluster that may be tested as often as desired will pass at some time by chance, and a passed trial limits the rate of interruptions without showing that every server is sound.

A sample plan for 2,304 servers

The plan combines this section and §6 for the hypothetical cluster of the running example. Its order and durations are our proposal, and an operator has to set the limits from its own servers. [proposed view of the module's authors]

1.  **Before delivery.** Agree with the supplier on tests, limits, periods, and the time for a repair.
2.  **Inventory.** Check all parts and links. Install the same versions of firmware and drivers everywhere, and start no load test until every server matches [Kisnah 2026, GPU burn-in guide, Planning the Burn-In]. Check that the plan of the cables itself connects every pair of servers.
3.  **Single GPUs and servers.** Run the diagnostic of the vendor at its highest level, then a load that computes and communicates at once, for a day. Here a repair restarts the clock. With the shares of this section, about 228 of the 2,304 servers leave for repair in steps 2 to 4 together.
4.  **Groups, racks, and all links.** Load every port at the same time, count errors before and after, and repair.
5.  **Storage.** Save a checkpoint of the planned size from all servers at once, and load it in the way that a restart will.
6.  **Whole job.** Start the planned job on 2,048 of the remaining 2,076 servers, with the other 28 as spare servers, and apply the rule of the box above. It ends after six or nine days. Assume, as in Lecture 5.3 §4, that half of the usual interruptions require another server, and add the remaining defective servers. About 23 servers then leave the job in three days, 41 in six, and 55 in nine. Without any return, the 28 spare servers would last less than four days. They are sufficient only if removed servers are repaired, pass the tests, and return within about two days. [Calculation: How long 28 spare servers last: Usual interruptions that need another server: 7.7 ÷ 2 = 3.9 a day; remaining defective servers after d days: 22.7 × (1 − e^(−24 × d ÷ 100)); 3 days: 11.6 + 11.7 = 23; 6 days: 23.2 + 17.3 = 41; 9 days: 34.8 + 20.1 = 55; Return after two days, by the rule of 5.3: 7.7 + 8.7 = 16.4 missing at first; 16.4 + 3 × √16.4 = 29, about the 28]
7.  **Entry into service.** The tests open each server, and their results are kept.
8.  **First weeks.** Record for each server that fails whether a test could have found it. This gives the first estimate of the share that the tests find.

Healthy servers need not wait for the others. Imbue used them while the rest was being repaired [Imbue 2024, ¶25]. It also found 10 to 20% more servers than a run needs [Imbue 2024, ¶111] helpful. For the running example, the calculation in Lecture 5.3 §4 leads to a much smaller reserve: 10 spare servers, or 18 if a group of eight can be removed at once, which is less than 1%. It assumes that the cluster has been accepted and that a removed server is replaced within a day.

**To remember.** Record which test would have found each later failure. Without this record, nobody can say how good the acceptance was.

Finding the part that has to be repaired

How long a server is away depends on whether the first repair replaces the right part. A server for accelerators contains over 100 replaceable parts [Google Cloud 2026, HardwareDx, Why rules-based systems hit a wall], and one faulty part can raise alarms in others.

Google described in 2026 a system that learns from earlier repairs and from the wiring of the server which part is probably at fault. The company compared it in live operation with its system of fixed rules. On 2,567 repairs of TPU servers and 225 of H100 servers [Google Cloud 2026, HardwareDx, Cutting repair time and speeding up cluster QA], the time that a server in service was away fell by 18.3% for GPUs and 16.1% for TPUs [Google Cloud 2026, HardwareDx, How Google Cloud uses AI to diagnose and repair data center hardware faster, ‘Yuanlin Wen’]. For new servers, the time for the tests and repairs before delivery fell by 28.3% for H100 GPUs and 25.1% for TPUs [Google Cloud 2026, HardwareDx, How Google Cloud uses AI to diagnose and repair data center hardware faster, ‘Yuanlin Wen’]. The post states no durations in hours and no uncertainty. A shorter repair has the same effect as a larger reserve, because fewer servers are missing at the same time (see Lecture 5.3 §4).

**To remember.** Count how often the first repair was the right one. A wrong part costs another repair and another complete test.

## 8. Published platforms

**In short.** Six operators have described seven platforms. Several solutions recur: four of the seven platforms have a scheduler of their own, and four test servers again in service or after a repair. The descriptions come from the operators themselves, usually report several changes at once, and seldom define their numbers.

The previous sections used single results of these platforms as examples. Side by side they show which solutions recur, and what is not described. “Not stated” means that we did not find it in the text cited, and not that the platform lacks it.

| Operator, year, and size                                | Scheduler                                                                                                                          | Storage for checkpoints                                                                                                  | Tests                                                                                                                               |
|:--------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------|
| OpenAI, 2021, 7,500 servers                             | Kubernetes with an addition for groups                                                                                             | object storage [OpenAI, Kubernetes at 7,500 nodes, Our workload]                                                         | at the start, then periodically                                                                                                     |
| DeepSeek, 2024, 10,000 A100                             | own                                                                                                                                | own file system, saved typically every 5 minutes [An et al. 2024b, VII-A Checkpoint Manager]                             | every week                                                                                                                          |
| Imbue, 2024, 4,088 H100                                 | not stated                                                                                                                         | store in the cluster, three copies                                                                                       | the fullest public account                                                                                                          |
| Meta MAST, 2024, about 100,000 GPUs in many regions     | own, on three levels                                                                                                               | not stated                                                                                                               | not stated                                                                                                                          |
| Poolside, 2026, jobs up to about 10,000 GPUs            | own, on Kubernetes                                                                                                                 | object storage [Abadji et al. 2026, Section 3.1 Architecture & Training, ‘Data Loading and Checkpointing’]               | not stated                                                                                                                          |
| Meta Prometheus, 2026, run of 32,768 GPUs as an example | not stated                                                                                                                         | several tiers, saved in the background [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc, Fault Recovery]    | quarantine after every repair [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc, Systematic Reduction of Interruptions] |
| Reflection, 2026, 6,144 GB300                           | own, on Kubernetes [Team et al. 2026c, Section 6.3 Compute Fleet and Workload Placement, ‘6.3.4 GPU Scheduling with Internal Sch…] | file system, saved in the background [Team et al. 2026c, Section 6.7 Fault Recovery, ‘6.7.3 Asynchronous Checkpointing’] | 2 to 2.5 h for new and repaired servers                                                                                             |

Sources, in the order of the rows: (OpenAI, Kubernetes at 7,500 nodes) (An et al. 2024b) (Imbue 2024) (Choudhury et al. 2024 (MAST)) (Abadji et al. 2026) (Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc) (Team et al. 2026c).

Four of the seven describe a scheduler of their own. This does not mean that a large laboratory has to write one. Organisations publish what is unusual, and a team that uses a common scheduler without difficulty has little to report.

The same caution applies to the numbers. We suggest three questions for reading such a report.

- **What was counted?** An allocation rate of 98% and an undefined utilisation of 99% are different quantities.
- **What else changed?** Poolside changed the store of the state, the choice of the jobs to stop, and the place of restarted programs together. The effect of each one is unknown.
- **Under which conditions?** OpenAI could ignore racks in 2021 because its network offered the full bandwidth between all racks [OpenAI, Kubernetes at 7,500 nodes, Our workload] and many jobs took whole servers. With racks of 72 connected GPUs, this simplification is no longer possible.

**To remember.** A report by an operator shows that a solution can work under its conditions. Before you adopt it, compare the size, the network, and the kind of jobs with your own.

## 9. Summary

**In short.** A platform collects servers for jobs that need all of them at once, shares the servers between teams, provides storage for short bursts, and admits only tested servers. Each task becomes harder with the size of the job.

- **One job.** Waiting, start-up, interruption, and repeated work add up. The researcher counts from the submission, the operator from the assignment.
- **Collecting servers.** A synchronous job receives all its servers or none. The wait grows with its share of the cluster, and the idle time with the square of its size. Backfill uses the gaps and depends on accurate time limits.
- **Racks.** The larger a unit is that has to be complete, the less often it is. Three developers use 64 of the 72 GPUs of a rack. How much this gains depends on whether servers fail one by one or whole racks together.
- **Sharing.** Borrowed servers can be taken back. A warned job loses little more than a start-up, an unwarned one also the work since its last checkpoint. The best choice of the job to stop depends on this difference. A priority without a price can lose its meaning.
- **Storage.** The largest burst that must not wait determines the store, and not the average.
- **Acceptance.** Tests proceed from one part to the whole cluster, because some faults appear only together. A server is closed until a test opens it.
- **What remains.** Some defective servers pass every test. For a large job, estimate their number and measure speed as well as errors. If defects show within days, the first week is the most difficult. We propose to judge the whole cluster by a planned rate of interruptions, whereas Kisnah’s guide demands the agreed hours without any.

## 10. Open questions

- **What share of the defective servers does an acceptance find?** The estimate in §7 depends on this number, and we found it for no published procedure.
- **How long do defects of current GPUs take to show?** The length of a burn-in depends on the distribution of these times. A single average, as in §7, is too simple.
- **How often are racks of 72 GPUs incomplete, and do their servers fail independently?** §2 assumes that they do. We know of a simulation with recorded faults of one cluster (see Lecture 1.2 §5), but of no count for real racks.
- **How much does a warning before a preemption gain in practice?** Two platforms give one, and none has published a comparison.
- **Do protected running times delay the largest jobs?** Ai2 names the risk and has published no measurement.

## 11. Check yourself

**Explain**

1.  A job needs 8 servers. Six are free, and yet two smaller jobs that were submitted later start first. Why can this be right?
2.  A cluster has an allocation rate of 100%, and no job makes progress. How is this possible, and which rule prevents it?

**Estimate**

3.  All 1,000 servers of a cluster are busy, and their jobs end evenly over the next 6 hours. How long does a job for 600 servers wait, and how many server-hours are idle meanwhile, if nothing else may start? Compare it with a job for 300 servers.
4.  Of 1,000 new servers, 5% are defective. A test finds 80% of these and rejects 2% of the sound ones by mistake. How many defective servers are among those that passed?

**Diagnose**

5.  All servers have passed a test of matrix products and a test of communication. The large job is nevertheless 4% slower than planned, and nothing is reported. Name two possible causes from this lecture, and the test that could show each.
6.  A store has an average load of 5% of its writing rate. The checkpoints of a job nevertheless take ten times as long at some times of the day. What do you suspect, and what do you do?

**Decide**

7.  An urgent job needs 10 servers, and none is free. Job X has 10 servers and saved 5 minutes ago. Jobs Y and Z have 5 servers each and saved 40 minutes ago. None can be warned. Which do you stop?
8.  The servers of a type with 18 in each rack are available 98% of the time. Do you plan a large job with complete racks or with 16 servers of each? What could change your decision?
9.  A colleague proposes a burn-in of 48 hours, because “early faults are then behind us”. What do you need to know in order to judge this?

Answers

1.  The large job cannot start with six servers. If the time limits show that the smaller jobs end before enough servers become free, or that they use servers which the large job will not need, they do not delay it (§1).
2.  Two jobs each hold a part of the servers that they need and wait for the rest. The servers are assigned but do not compute. The rule is to assign all servers of a job or none (§2).
3.  600 ÷ 1,000 × 6 h = 3.6 h, and 600 × 3.6 h ÷ 2 = 1,080 server-hours. For 300 servers it is 1.8 h and 270 server-hours. Twice the size gives twice the wait and four times the idle time (§2).
4.  50 are defective, and 10 of them pass. Of the 950 sound ones, 19 are rejected and 931 pass. Among the 941 accepted servers, 10 are defective, or 1.1% (§7).
5.  A server that is slow only while it computes and communicates, which a test that overlaps both can show (§6). A GPU that is slow for a part of the time, which only repeated measurements under a load like the training can show (§7).
6.  Bursts of several jobs coincide. Compare the times at which the jobs save, and let them save at different moments or in the background, before you consider a faster store (§5).
7.  X loses 10 × 5 = 50 server-minutes, Y and Z together 10 × 40 = 400. Stop X, although it is the largest job. With a warning, both choices would cost the same, a new start-up on ten servers (§4).
8.  With 16 of 18, because 88% of the servers are then usable, against 70% with complete racks. The decision could change if other jobs can use the incomplete racks, if the servers of a rack usually fail together, or if the job gains much from groups of 72 GPUs (§2).
9.  How long the relevant defects take to show under this load. At 100 hours on average, with the same chance in every hour, 48 hours find 38% of them. In addition, whether the load contains the patterns that trigger the defects, whether speed is measured, and whether the clock was restarted after repairs (§7).

## 12. Limits of the evidence

**In short.** Almost everything that is known about these platforms was written by their operators. The calculations of this lecture are ours. They show how large an effect can be, and not how large it was on a certain cluster.

Five limitations are most relevant to the conclusions.

- **Operators describe themselves.** They choose what to publish, and nobody else can repeat their measurements. This holds for the companies and for the research institute alike.
- **Several changes at once.** The gains reported by Poolside, Alibaba, and Ai2 each followed several changes together, or compare two periods.
- **Few observations.** That about one new server in ten is faulty rests on two installations, which counted different things. It is no general rate.
- **Assumed values.** The cluster of 2,304 servers, the limit of 8 hours, the share of new servers that are defective, the share of these that the tests find, and the 100 hours until a defect shows are assumptions. The method can be used with other values.
- **Independence.** The calculations assume that servers become free, fail, and are repaired independently. A failure of a whole rack or a common deadline of several teams violates this. For racks, the result of §2 then favours 16 of 18 servers less.

Statements without a coloured underline are common engineering knowledge or our own summary. This applies in particular to the day of the small cluster in §1 and to the list of steps in §6.

**To remember.** The calculations show how a loss arises under stated assumptions, and not how large it is on a given cluster. Repeat the calculations with your own number of servers, limits, and rejected servers.

Table of evidence

The table lists the main results with their sources and limits.

| Result                                                                                            | Source                        | Kind and limits                                                                                                         |
|:--------------------------------------------------------------------------------------------------|:------------------------------|:------------------------------------------------------------------------------------------------------------------------|
| Collecting 2,048 of 2,304 servers takes 7 to 9 h                                                  | our calculation               | two assumptions about the running jobs                                                                                  |
| If servers fail independently, 16 of 18 are the better choice below about 99.35% availability     | our calculation               | lower threshold if whole racks fail; Meta, Microsoft, and Reflection use 64 of 72 GPUs, but none has published the gain |
| A slow state store delayed placement by tens of minutes                                           | Poolside 2026                 | report of the operator, three changes together                                                                          |
| Borrowed jobs finished 24% earlier when the lost work decided which job to stop                   | Alibaba 2026                  | the operator’s own comparison; the authors attribute the gain to this rule, but three functions differed                |
| Waits were shorter after shares of time had replaced free priorities, at an equal allocation rate | Ai2 2026                      | two periods, 30 days, no control group; users of interactive sessions were worse off                                    |
| In two installations, about 10% of the new servers were faulty                                    | Imbue 2024, Microsoft 2024    | two single observations with two definitions, no general rate                                                           |
| Some faults appear only when parts work together                                                  | Microsoft, Imbue, Kang et al. | single cases without a rate                                                                                             |
| A learned diagnosis shortens the time in repair by 16 to 18%                                      | Google 2026                   | the operator’s own test in live operation against its system of rules; peer reviewed, according to its post             |

## Further reading

- Imbue, *From bare metal to a 70B model: infrastructure set-up and scripts* (2024): the most detailed public account of a cluster from delivery to the first large run, including the mistakes (Imbue 2024).
- Choudhury et al., *MAST* (2024): quotas, priorities, and preemption for training, with definitions of the numbers (Choudhury et al. 2024 (MAST)).
- Xiong et al., *SuperBench* (2024): how tests and pass marks are chosen when nobody knows which servers are faulty (Xiong et al. 2024 (SuperBench)).
- Ai2, on its scheduler (2026): what goes wrong with free priorities, and what replaced them (Ai2 2026, GPU scheduling).
- Kisnah, a guide to burn-in (2026): commands and an order for the tests, from practice (Kisnah 2026, GPU burn-in guide).

## References

- Abadji et al. 2026. Laguna M.1/XS.2 Technical Report. https://arxiv.org/abs/2605.27605
- Ai2 2026, GPU scheduling. Impactful scheduling for GPU clusters. https://allenai.org/blog/impactful-scheduling
- An et al. 2024b. Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning. https://arxiv.org/abs/2408.14158
- Bekman, evaluate-cluster. stas00/ml-engineering: skills/evaluate-cluster/SKILL.md. https://github.com/stas00/ml-engineering/blob/master/skills/evaluate-cluster/SKILL.md
- Choudhury et al. 2024 (MAST). MAST: Global Scheduling of ML Training across Geo-Distributed Datacenters at Hyperscale. https://www.usenix.org/system/files/osdi24-choudhury.pdf
- Cui et al. 2025a. Story of Two GPUs: Characterizing the Resilience of Hopper H100 and Ampere A100 GPUs. https://arxiv.org/abs/2503.11901
- deepseek-ai/3FS. deepseek-ai/3FS. https://github.com/deepseek-ai/3FS
- Gangidi et al. 2024 (Meta RoCE). RDMA over Ethernet for Distributed AI Training at Meta Scale. https://engineering.fb.com/wp-content/uploads/2024/08/sigcomm24-final246.pdf
- Google Cloud 2025, 130,000-node cluster. How we built a 130,000-node GKE cluster. https://cloud.google.com/blog/products/containers-kubernetes/how-we-built-a-130000-node-gke-cluster
- Google Cloud 2026, HardwareDx. How Google Cloud Uses AI to Diagnose and Repair Hardware Faster. https://cloud.google.com/blog/topics/ai-infrastructure/how-google-cloud-uses-ai-to-diagnose-and-repair-hardware-faster
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Hao et al. 2026 (AITurbo). Fast Cloud Storage for AI Jobs via Grouped I/O API with Transparent Read/Write Optimizations. https://www.usenix.org/system/files/fast26-hao.pdf
- Heterogeneity at Hyperscale: Characterization and Scheduling. Heterogeneity at Hyperscale: Characterization and Scheduling of Large Production AI Clusters at Alibaba (Operational Systems). https://www.usenix.org/system/files/osdi26-li-suyi.pdf
- Imbue 2024. From bare metal to a 70B model: infrastructure set-up and scripts. https://imbue.com/blog/70b-infrastructure
- Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Superc. Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Supercluster. https://engineering.fb.com/2026/10/19/data-center-engineering/inside-prometheus-meta-gigawatt-scale-supercluster/
- Introducing JobSet. Introducing JobSet. https://kubernetes.io/blog/2025/03/23/introducing-jobset/
- kai-scheduler/KAI-scheduler. kai-scheduler/KAI-scheduler. https://github.com/kai-scheduler/KAI-scheduler
- Kang et al. 2026a. From Detection to Recovery: Operational Analysis on LLM Pre-training with 504 GPUs. https://arxiv.org/abs/2605.09370
- Kisnah 2026, GPU burn-in guide. GPU Burn-In at Scale: Commands, Gates, and Troubleshooting for NVIDIA and AMD Clusters. https://www.rik-kisnah.ai/posts/gpu-burn-in-at-scale-reference-guide/
- Kokolis et al. 2024. Revisiting Reliability in Large-Scale Machine Learning Research Clusters. https://arxiv.org/abs/2410.21680
- Kubernetes v1.38, workload-aware scheduling. Kubernetes v1.38: Workload-Aware Scheduling Core Is Now Beta. https://kubernetes.io/blog/2026/12/17/kubernetes-v1-38-workload-aware-scheduling/
- Kueue, topology-aware scheduling. Topology-Aware Scheduling. https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/
- MAI-Thinking-1: Building a Hill-Climbing Machine. MAI-Thinking-1: Building a Hill-Climbing Machine. https://microsoft.ai/wp-content/uploads/2026/06/main_20260602_2.pdf
- MLCommons 2025, MLPerf Storage v2.0. Announcing the MLPerf Storage v2.0 Checkpointing Workload. https://mlcommons.org/2025/08/storage-2-checkpointing/
- NVIDIA 2024, block scheduling in Slurm. Gaining more control over node scheduling with the Topology/Block Plugin. https://slurm.schedmd.com/SLUG24/NVIDIA-Craig_Tierney.pdf
- NVIDIA 2026, GPU topology in Slurm. Mastering GPU Topology: Optimize Multi-Node Workload Placement. https://slurm.schedmd.com/SC26/GPU_Topology.pdf
- OpenAI, Kubernetes at 7,500 nodes. Scaling Kubernetes to 7,500 nodes. https://openai.com/index/scaling-kubernetes-to-7500-nodes/
- Slurm, scheduling guide. Slurm Workload Manager. https://slurm.schedmd.com/sched_config.html
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Xiong et al. 2024 (SuperBench). SuperBench: Improving Cloud AI Infrastructure Reliability with Proactive Validation. https://www.usenix.org/system/files/atc24-xiong.pdf
- Zhao et al. 2023 (Tectonic-Shift). Tectonic-Shift: A Composite Storage Fabric for LargeScale ML Training. https://www.usenix.org/system/files/atc23-zhao.pdf
