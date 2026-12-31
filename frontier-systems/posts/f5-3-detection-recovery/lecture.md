# Failure detection and recovery

Source: https://xserban.github.io/folia/frontier-systems/posts/f5-3-detection-recovery/ · Version 0.21 (2026-12-26) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture follows one failure of a large training job from its occurrence to the first new step of training. It gives a time for each stage, shows which techniques shorten it, and compares their benefit with their cost. The lecture builds on 1.4 §3 (effective training time), 1.5 §6 (hangs), and 5.1 (failures at large scale).*

## Introduction

A synchronous training job proceeds step by step, and in every step all accelerators have to exchange data. If one of them fails, the others wait for it, and the whole job stands still. On thousands of servers this happens several times a day (see Lecture 5.1 §1). The number of such failures can be reduced only slowly, whereas the time that each of them costs depends largely on how the job is operated.

This time is composed of several stages. The failure has to be detected, the faulty server has to be identified and replaced, and the programs have to be started again with a saved state. Each stage has its own causes of delay and its own remedies, and an improvement of one stage helps little if another one takes much longer. The lecture therefore follows one failure from its occurrence to the first new step of training, assigns a time to each stage, and asks for each technique which of these times it shortens.

Lecture 0.2 §3 showed which systems of a stack take part in a recovery. Here each stage is examined in detail.

Three things are assumed to be known. Lecture 1.4 (§3) introduced the effective training time, the share of the elapsed time in which a job makes lasting progress. Lecture 0.1 (§4) explained how a run is monitored, and Lecture 1.5 (§6) what a hang is and how its cause is found in one’s own program.

**Running example.** As in all lectures of Part 5, the example is the training of Llama 3 405B on 16,384 H100 GPUs, or 2,048 servers with eight each. It had 419 unexpected interruptions in 54 days [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…], one every 186 minutes. Meta’s report does not state how long a restart took, so the times of the stages are assumed in this lecture and compared with published values from other jobs.

**Outline.** The background names the stages. §1 follows one failure through them, first in a small invented job and then in the running example, and compares published restarts. §2 to §4 treat the stages in their order: detection, localisation, and the replacement of a server with the start-up of the job. §5 describes methods that keep a part of the job running. §6 combines the results into a decision about which stage to improve first.

**To remember.** The cost of a failure is the sum of several stages. Know the duration of each one before you decide which to shorten.

## Background: the stages of a recovery

**In short.** A restart consists of four stages: detection, localisation, replacement, and start-up. It ends with the first step of training after the failure. Two further losses follow, the work that has to be repeated and the time until the usual speed has returned.

Reports divide a recovery in different ways and often give only one total. This lecture uses one division throughout, so that times from different jobs can be compared.

### Four stages and two further losses

The time from the interruption of a job to its first new step is called the *restart*. It has four stages.

1.  **Detection.** The time from the failure to an alarm. All GPUs wait, but no message has been raised yet.
2.  **Localisation.** The time from the alarm to a decision about which servers are suspected.
3.  **Replacement.** The time until a complete set of working servers is available. It is zero if the job continues on the same servers.
4.  **Start-up.** The programs start on all servers, the connections between the GPUs are established, and the last checkpoint is loaded.

With the first step the restart is over, but not the loss. The job resumes from the last checkpoint, so it first repeats the steps that it had completed since then. This *repeated work* takes on average half the interval between two checkpoints, because a failure can occur at any moment of it (see Lecture 1.4 §3). Moreover, the first steps after a restart can be slower than usual. The time until the job is as fast as before is the *return to full speed*.

**An example of the terms.** The network card of a server fails at 12:00. After ten minutes a timeout ends the job, which completes the detection. A test shows which server cannot be reached, and this is the localisation. A spare server takes its place, which is the replacement. During the start-up, all programs load the checkpoint of 11:45, and the first step of training follows. The job then repeats the work of 15 minutes before it makes any progress.

**To remember.** A published recovery time can end with the first step, with the repeated work, or with the return to full speed. Check which one is meant before you compare.

## 1. The timeline of one failure

**In short.** In a small example with assumed times, a restart takes 27 minutes, and most of them pass before any program starts again. With improvements of all four stages it takes 5 minutes. In a job of the size of Llama 3’s, each minute of the restart costs about half a per cent of the time. In a job eight times as large, each further minute reduces the effective training time by about 4% of its value. Published restarts take between about 6 and more than 50 minutes. Which stage is the longest differs from case to case, and the usual speed can return much later than the first step.

The four stages follow one another, so their times add up. A timeline of a single failure therefore already shows where the largest delay lies. The first example is invented and uses whole minutes. The same times are then applied to a large job and compared with measured ones.

### A job on ten servers

A team trains a model on ten servers with eight GPUs each. The job writes a checkpoint every 15 minutes, the last one at 9:52. At 10:00 one server stops responding. The team relies on the default settings of its software and on manual work.

| Stage         | What happens                                                      | Duration | Clock |
|:--------------|:------------------------------------------------------------------|---------:|------:|
| Detection     | The other nine servers wait until a timeout ends the job          |   10 min | 10:10 |
| Localisation  | Short tests on all servers identify the one that does not respond |    5 min | 10:15 |
| Replacement   | The job is submitted again and receives ten servers               |    8 min | 10:23 |
| Start-up      | The programs start, connect, and load the checkpoint of 9:52      |    4 min | 10:27 |
| Repeated work | The steps from 9:52 to 10:00 are computed again                   |    8 min | 10:35 |

The restart takes 27 minutes, and at 10:35 the job is where it was at 10:00. The first 23 minutes pass before the programs are started again. The longest stage is the detection, in which the job only waits for an alarm. The repair of the defective server does not appear in the table, because the job does not have to wait for it.

> **Calculation.** The ten servers before the improvements: Restart: 10 + 5 + 8 + 4 = 27 minutes; With 8 minutes of repeated work: 27 + 8 = 35 minutes; 80 GPUs × 35 ÷ 60 = 47 GPU-hours

Each stage can be shortened by a different measure. A monitor that observes the progress of the steps raises the alarm after 1 minute. Records of all servers that are compared automatically show the suspect after 1 more. A spare server that has already been tested joins after 1 minute, while the other nine remain in the job. If the start-up avoids unnecessary waiting, it takes 2. The restart now takes 5 minutes, and with the repeated work the failure costs 13 minutes in place of 35.

> **Calculation.** The ten servers after the improvements: Restart: 1 + 1 + 1 + 2 = 5 minutes; With the repeated work: 5 + 8 = 13 minutes

No single measure would have been sufficient. Even an immediate detection would still leave 17 minutes of restart. After the improvements the repeated work is the largest part, so the next measure would be to save the state more often, which is the subject of Lecture 5.2.

**To remember.** Write down a time for each stage of several real restarts, because one failure need not be typical. After each improvement measure again, since another stage is then the longest.

### The same failure in a job on 16,384 GPUs

In a small job such a failure is rare. In a large one the same sequence occurs several times a day, and its cost becomes a noticeable share of the total time.

**What one minute costs.** In the running example, 186 minutes pass on average between two interruptions. Every additional minute of the restart therefore costs 1 of 186 minutes, or about 0.54% of the time, on all GPUs. This corresponds to 273 GPU-hours for each interruption, and to seven hours of the whole job in 54 days.

> **Calculation.** One minute of the large job: 54 days × 1,440 minutes ÷ 419 = 186 minutes between interruptions; 1 ÷ 186 = 0.54%; 16,384 GPUs ÷ 60 = 273 GPU-hours; 419 interruptions × 1 minute = 7.0 h in 54 days

**The whole restart.** Assume the same times as for the ten servers, although some stages usually take longer in a larger job. With a checkpoint every 15 minutes, 7.5 minutes of work are repeated on average. One failure then costs 34.5 minutes before the improvements and 12.5 minutes after them. As in Lecture 1.4 (§3), each checkpoint is assumed to stall the job for half a minute. As long as a restart is short compared with the time between interruptions, the shares can be added. With the slow restart, 34.5 of 186 minutes are 19%, and with the checkpoints (3%) about 22% of the time is lost. With the fast one, 12.5 of 186 minutes are 7%, and together 10% is lost. The exact form of Lecture 1.4 gives an effective training time of 80% and 90%. With the times assumed here, the 5 minutes of Lecture 1.4 require an improvement of all four stages.

> **Calculation.** Effective training time with both restarts: Before: 27 + 7.5 = 34.5 minutes for each interruption; after: 5 + 7.5 = 12.5 minutes; 16,384 GPUs, exact form of Lecture 1.4: 80% before, 90% after; 131,072 GPUs, one interruption in 23 minutes: 21% before, 55% after

**Comparison with the real run.** Meta reports more than 90% [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…] for Llama 3. This value cannot be compared directly with the calculated ones. The report defines it as the time of useful training divided by the elapsed time, and does not say whether checkpoints, repeated work, and the slow steps after a restart are deducted. The standstill of a restart, however, is lost time under any definition. A slow restart would cost 27 of 186 minutes, or 14.5%, which is more than the whole reported loss of less than 10%. If this value covers the same 54 days, it rules out the slow restart. The example thus describes default settings and manual work, and not Meta’s run.

**Eight times the size.** With 131,072 GPUs at the same failure rate, an interruption occurs every 23 minutes. A restart of 27 minutes is then longer than the average time between two failures. The shares can no longer be added, because 34.5 of 23 minutes would be 150%. Many failures now occur during a restart, which has to begin again, and the exact form of Lecture 1.4 includes this. It leaves only 21% of the time for training, and 55% with the fast restart. Both values assume that the stages take no longer in the larger job, so they are rather too high.

**Figure 1.** One failure, stage by stage. Before the improvements, 27 of the 34.5 minutes belong to the restart, and the detection is the longest stage. With all four improvements the restart takes 5 minutes, and the repeated work becomes the largest part. *Try:* switch off single improvements and observe which one matters most. Then select 131,072 GPUs, where the effective training time falls from 90% to 55% although the timeline remains the same. *Simplified:* all times of the stages are assumed. A larger job usually needs longer for the start-up. The effective training time includes checkpoints of half a minute every 15 minutes, and failures occur at random at the rate of Llama 3.

Figure 1 shows both cases. The times are assumed, but they are of a realistic size. Ten minutes is the default timeout of PyTorch [Wan et al. 2025, Table 3]. ByteDance reports 2 to 15 minutes for the localisation [Wan et al. 2025, 2.2. Observations on Training Incidents] of failures with a clear message, and about 8 minutes for a new submission on 128 servers [Wan et al. 2025, Table 7]. The last value extends until the job resumes, so it may already contain a part of the start-up, and the assumed 8 minutes are rather too long. For the start-up, two of the jobs in the next subsection needed a little more than 4 minutes.

**To remember.** The cost of one more minute of restart is one minute divided by the time between two interruptions. In a job of 16,384 GPUs at Llama 3’s rate this is half a per cent, and it grows with the number of GPUs. If the restart is no longer short compared with this time, use the exact form of Lecture 1.4.

### Published restarts

Few reports divide a restart into its stages, and they do not begin and end their measurement at the same event. The table therefore states for each case what was measured. Where the end is stated, repeated work is not included.

| Job                                                              | Measured from and to                                                                            | Published parts                                                                                                                                                                                     |                                                                                           Total |
|:-----------------------------------------------------------------|:------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------:|
| Alibaba, 256 GPUs, 2023, manual recovery after a transient fault | from the start of a hang to the end of the start-up, one possible course                        | hang up to 30 min, new submission 9, start-up 14 [He et al. 2023, Section 1 Introduction]                                                                                                           |                                                                                    up to 53 min |
| A cloud provider, 8,192 GPUs, 2026                               | from the stop of the old job to the end of the start-up, without detection and localisation     | stop and replacement 2.0 min, start-up 4.45 [TrainMover: An Interruption-Resilient Runtime for ML Trainin, Section 2.3 Limitation on Existing Solutions]                                            |                                                                               6.5 min (average) |
| ByteDance, more than 10,000 GPUs, 2024                           | from the failure to the end of the tests                                                        | detection and tests less than 10 min (average) [Jiang et al. 2024, Section 6.3 Problems Discovered and Fixed]                                                                                       |                                                                                      not stated |
| Beam (Reflection AI), 6,144 GPUs, 2026                           | from the failure to the first new step                                                          | detection, stop, and replacement 5.5 min, start-up 4.2 [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’]                                                     |                                                                         9.7 min (median of 103) |
| Beam 2.0, the next model, 2026                                   | not defined                                                                                     | not stated                                                                                                                                                                                          | 6.3 min (median) [Reflection 2026, Beam 2.0 post, 92.4% goodput with agentic system monitoring] |
| Meta, about 100,000 GPUs, 2026                                   | from the stop of the job to the end of the first step, detection and localisation not mentioned | single tests: connections more than 3 min, new servers up to 5 [Salpekar et al. 2026, Section 3 Challenge: Scaling to 100K GPUs, ‘Finding a replacement GPU (Allocation)’], less with spare servers |                                     up to 10 min [Salpekar et al. 2026, Section 1 Introduction] |

The first two rows describe an ordinary restart, with which the authors compare a system of their own. The value for 8,192 GPUs was given to them by a cloud provider that they do not name. The other rows are the operators’ own values (He et al. 2023) (TrainMover: An Interruption-Resilient Runtime for ML Trainin) (Jiang et al. 2024) (Team et al. 2026c) (Reflection 2026, Beam 2.0 post) (Salpekar et al. 2026). They cannot be ranked. An average, a median, and an upper value answer different questions, and a time without the detection omits the stage that can be the longest.

> **Calculation.** Sum of the stages at Alibaba: 30 + 9 + 14 = 53 minutes until the first step; 53 + 15 = 68 minutes with the repeated work

> **Calculation.** Stages of the restart on 8,192 GPUs: Stop and new servers: 0.52 + 1.5 = 2.0 minutes; Loading 1.56 + connections 1.09 + warm-up 1.80 = 4.45 minutes; Together 6.47 minutes

The table nevertheless shows that the longest stage is not the same everywhere. At Alibaba in 2023 it was the timeout. In the job on 8,192 GPUs it was the start-up, but detection and localisation were not measured there. In a further case it was the localisation. For a job on 2,400 GPUs, Alibaba reported that failures consumed 31% of the time [Dong et al. 2024a, IV-B Results, ‘IV-B 1 The Evaluations on C4D’s Effectiveness’], and the diagnosis and isolation of the fault alone almost 20% [Dong et al. 2024a, Table in IV-B Results, ‘IV-B 1 The Evaluations on C4D’s Effectiveness’], or nearly two thirds of the loss. Without tools, the search for the cause could take hours or even days [Dong et al. 2024a, IV-B Results, ‘IV-B 1 The Evaluations on C4D’s Effectiveness’].

> **Calculation.** Share of the diagnosis in the lost time: 19.65 ÷ 31.19 = 63%

Half a year later, after the introduction of an automatic diagnosis, the loss in this job was 1.2%. The new system does not account for all of this improvement, since the rate of errors had fallen to less than a third in the same period [Dong et al. 2024a, IV-B Results, ‘IV-B 1 The Evaluations on C4D’s Effectiveness’], and checkpoints were written more often. The authors evaluated a system of their own.

**To remember.** Published restarts take from about 6 minutes to almost an hour, and the longest stage differs between clusters. Measure your own restart, because the remedy for one cluster can have little effect in another.

Stages that grow with the size of the job

Some parts of a restart take longer in a larger job, so a restart that is fast in a test on a few servers can be slow at full size.

The clearest example is the connections between the GPUs. Meta measured, with its own version of NCCL, the library for the communication between GPUs, 17 seconds with 16,000 GPUs and about 200 seconds with 98,000 [Salpekar et al. 2026, Section 3 Challenge: Scaling to 100K GPUs, ‘NCCL initialization’]. The number of GPUs increased by a factor of six and the time by a factor of almost twelve. Other parts, such as starting PyTorch and loading the checkpoint, did not grow significantly [Salpekar et al. 2026, Section 3 Challenge: Scaling to 100K GPUs, ‘Other loading overhead’].

ByteDance reports an increase for the submission of a job as a whole. After changes of the program this took 454 seconds with 128 servers and 768 seconds with 1,024 [Wan et al. 2025, Table 7], with 16 GPUs in each. The assumed 8 minutes of the example correspond to the smaller job.

Meta concludes that, despite much effort, the recovery time can hardly be kept constant when the scale increases [Salpekar et al. 2026, Section 3 Challenge: Scaling to 100K GPUs, ‘Summary and analysis’]. A larger job is thus affected twice: it fails more often, and each failure can take longer.

**To remember.** Measure the restart at full size before the run. A test on a few servers does not show the stages that grow with the number of GPUs.

### The return to full speed

In most reports the recovery ends with the first step. In at least one run, however, a considerable part of the loss occurred afterwards.

The developers of Beam measured the utilisation after each restart. It increased only gradually. The median time until 90% of the usual value was 34 minutes, and until 95% it was 50 minutes [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’]. Together with the start-up, a typical restart cost about an hour [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’], although the median time to the first step was less than ten minutes. In 19 cases the next failure occurred before the usual speed had returned [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’].

The job was not idle during this hour, so the loss is smaller than an hour. The report allows an estimate. The utilisation was 21% in the steady state, and 18% on average over all steps because of the slow phases [Team et al. 2026c, Section 6.5 Performance]. About one seventh of the possible work was thus lost in this way. This loss does not appear in the effective training time, because the team counted it in the utilisation [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’].

> **Calculation.** Speed lost after restarts in Beam: 1 − 18 ÷ 21 = 14%

Beam is the only run for which we found a measurement of the whole phase, and the passages that we read give no cause. Meta reports for its large tests only the first step, which can take several minutes in place of about 20 seconds [Salpekar et al. 2026, Section 3 Challenge: Scaling to 100K GPUs, ‘“First-step” overhead’]. How common a slow phase of this length is remains open. Whether it exists in a given job is easily determined, because the time of each step is usually recorded.

**To remember.** Measure a restart until the usual step time has returned, and not only until the first step. The slow phase can cost more than the restart itself.

Two estimates of the loss in Beam’s slow phase

The loss in the slow phase can be estimated in two ways from the report, and the results differ.

The first way uses the medians. If the speed increases evenly to 90% in 34 minutes, and then more slowly to 95% and 100%, the lost work corresponds to about 20 minutes at full speed. The second way uses the utilisation. One seventh of the time that Beam spent on steps, including the 12% that were later discarded [Reflection 2026, Beam 2.0 post, 92.4% goodput with agentic system monitoring], divided by its 103 recoveries [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’], is 39 minutes for each. Since both utilisations are rounded, the second value can lie between 27 and 51 minutes.

> **Calculation.** Speed lost after a restart in Beam, two estimates: From the medians: an even rise to 90% after 34 minutes and 95% after 50, and on to 100%: 34 × 0.55 + 16 × 0.075 + 16 × 0.025 = 20 minutes at full speed; Time spent on steps: 77% retained + 12% discarded = 89%; From the utilisation: 21.9 days × 1,440 × 89% × (1 − 18 ÷ 21) ÷ 103 = 39 minutes

The estimates need not agree. A median hides the longest cases, whereas the 18% are an average over all executed steps [Team et al. 2026c, Table 25]. Both estimates exceed the median restart of 9.7 minutes.

**To remember.** In Beam, the slow phase after a restart cost the equivalent of about 20 to 40 minutes at full speed, at least twice as much as the median restart.

## 2. Detection

**In short.** A timeout detects every stop, but only after many minutes, and one that is too short also ends healthy jobs during a long pause. Other signals are faster: the time since the last step, messages from every server, the state of the hardware, and the progress inside the communication. With them, companies report detection within seconds to about a minute. Every fast alarm can also be wrong, and a false alarm costs a complete restart and the repeated work.

In the example of §1, detection was the longest stage, although nothing is done in it. The delay is a matter of definition: a job that waits looks the same as a job that has stopped, until a rule decides that it has waited too long. This section compares such rules.

### The limits of a timeout

When a server fails without a message, the others reach the next collective, an operation in which all GPUs of a group exchange data, and wait there. PyTorch ends the job when a collective has not finished within 10 minutes (see Lecture 1.5 §6).

A much shorter timeout appears to be the obvious remedy. The obstacle is that healthy jobs also have long pauses. While a checkpoint is saved, the other GPUs may wait for minutes (see Lecture 1.5 §6 for a job with about two). After a restart, the first step can take several minutes at Meta, in place of about 20 seconds [Salpekar et al. 2026, Section 3 Challenge: Scaling to 100K GPUs, ‘“First-step” overhead’]. If a collective waits during such a pause, a limit below its duration ends a job in which nothing has failed. The limit must therefore exceed the longest normal pause, which PyTorch cannot know in advance. In a job whose pauses are known, a shorter value is possible.

A second timeout has to be distinguished from this one. NCCL also limits the time of a single transfer, and its default expires very quickly. ByteDance describes network cards whose connection was interrupted and returned after several seconds [Jiang et al. 2024, Section 6.3 Problems Discovered and Fixed]. NCCL reported a failure before this, so the team recommends a larger value [Jiang et al. 2024, Section 6.3 Problems Discovered and Fixed]. This is a reason to extend a limit of seconds, but not to keep one of 10 minutes. For Beam 2.0, Reflection names shorter timeouts of NCCL [Reflection 2026, Beam 2.0 post, 92.4% goodput with agentic system monitoring] among the measures that shortened its restarts, without stating which timeout or its value.

A rule that observes only silence cannot distinguish a long pause from a failure. A faster detection therefore requires a second source of information.

**To remember.** Keep the timeout as the last safeguard, and longer than the longest normal pause of your job. For a fast detection, add a signal that shows more than silence.

### Faster signals

A training job is unusually regular. Each step does the same work and takes nearly the same time, so a deviation is visible early. The most direct signal is therefore the time since the last completed step.

Alibaba uses this signal in its system Unicron. In a job on 256 GPUs, normal steps typically exceeded the average by no more than about 10% [He et al. 2023, Section 4.1 Error Detection], and an alarm after three times the average step time [He et al. 2023, Section 4.1 Error Detection] proved a practical compromise between speed and accuracy. Meta chose the same factor for the timeout of the method in §5. With steps of about 20 seconds, it set the limit to 60 seconds [Salpekar et al. 2026, Section 4.1 Overview, ‘Failure detection’].

In the running example, a step takes about 6.2 seconds: it processes 16.8 million tokens, or 1,024 for each GPU, at 165 tokens a second (see Lecture 1.4 §2 for this rate). An alarm after three steps would come after 19 seconds, in place of 10 minutes. However, if a checkpoint stalls the job for half a minute, this pause lasts as long as five steps and would raise the alarm every 15 minutes. The monitor therefore has to know about planned pauses, such as checkpoints, evaluations, and the first steps after a restart.

> **Calculation.** An alarm after three steps: 3 × 6.2 s = 19 s; A checkpoint that stalls the job for 30 s lasts as long as 5 steps

The time of the steps shows that something is wrong, but not where. Further signals from the servers are faster in some cases and also indicate a location. The table lists the most common ones, with the times that companies report for their own systems.

| Signal                                                                 | What it detects                                                    | Reported time to an alarm                                                                                     | What it can miss                            |
|:-----------------------------------------------------------------------|:-------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------|:--------------------------------------------|
| Error messages and ended processes                                     | crashes with a message                                             | about 60 s [Wan et al. 2025, 2.2. Observations on Training Incidents] (ByteDance)                             | hangs and slow servers                      |
| Time since the last step                                               | every stop                                                         | three steps [He et al. 2023, Section 4.1 Error Detection] (Alibaba)                                           | small slowdowns                             |
| Heartbeat, a short message that each server sends at regular intervals | a dead server or process                                           | not reported                                                                                                  | a process that lives but no longer computes |
| Queries of the hardware every few seconds                              | a lost GPU, a broken network card, a fault of the operating system | 2 to 60 s, depending on the part [Wan et al. 2025, Table 3], given by the interval of the queries (ByteDance) | faults that no part reports                 |
| Progress inside the communication                                      | a transfer that no longer advances                                 | within 15 s in 90% of the cases [Deng et al. 2025 (Mycroft), Abstract] (ByteDance)                            | faults outside the communication            |

A heartbeat proves that a process exists, and not that it advances. ByteDance therefore sends further information with it, such as the amount of traffic in the network. If the traffic ceases entirely, the recovery starts automatically [Jiang et al. 2024, Section 4.2 Data Collection and Analysis]. The signal from inside the communication requires only a few observers. Because all GPUs wait for each other, a stop reaches the whole cluster within a few hundred milliseconds [Deng et al. 2025 (Mycroft), Section 4.1 Opportunities], so that at most 10 GPUs are sampled [Deng et al. 2025 (Mycroft), Section 4.3 Real-time Trigger Mechanism].

**To remember.** Watch the time since the last step, and combine it with signals from the servers. Three times the usual step time is a reasonable first limit, provided that the monitor knows the planned pauses.

### The cost of a false alarm

An alarm that ends a healthy job causes the damage that it should prevent. How sensitive a monitor may be follows from a comparison of both costs.

The running example computes at most about 13,900 steps a day. Assume first that all its interruptions are hangs, which would otherwise be noticed only by the timeout of ten minutes. Suppose further that one healthy step in 10,000, an assumed value, is so slow that the alarm sounds. With the fast restart of §1, each false alarm costs at most 12.5 minutes, or 10.5 if no server is replaced and the minute of detection is omitted. About 17 minutes a day are lost at most. The faster detection saves 75 minutes a day, and the alarm is worthwhile. If one step in 1,000 raises it, up to 174 minutes are lost, and the ten-minute timeout would have been better. The limit is six or seven false alarms a day, or 75 divided by 12.5 or 10.5 minutes.

> **Calculation.** False alarms against a faster detection: 86,400 s ÷ 6.2 s = about 13,900 steps a day; One false alarm in 10,000 steps: 1.4 a day × 12.5 minutes = 17 minutes; One in 1,000: 14 a day × 12.5 minutes = 174 minutes; Gain: 7.8 interruptions a day × (10 minutes − 19 s) = 75 minutes; Only one interruption in ten is a hang: 75 ÷ 10 = 7.5 minutes; Without detection and replacement: 12.5 − 2 = 10.5 minutes, and 75 ÷ 10.5 = 7 false alarms a day

The result changes if most failures end with a message, which gives an alarm after about a minute without any monitor. If only one interruption in ten is a hang, the monitor saves about 7.5 minutes a day, and even one false alarm in 10,000 steps costs more than that.

An alarm need not end the job at once. ByteDance distinguishes by the kind of signal. A server whose GPU is lost is removed immediately [Wan et al. 2025, 4.1. Proactive Real-time Checks], because the message is unambiguous. For a fault of the network the system tolerates several alarms, for example two within five minutes, before it removes a server [Wan et al. 2025, 4.1. Proactive Real-time Checks], because many of them pass.

**Slow faults.** A limit of three steps cannot detect a server that makes each step 10% longer, although this costs 2.2 hours a day (see Lecture 5.1 §5 for such faults). For these a second rule with another consequence is suitable. It compares the step time of the last minutes with that of the days before, and a lasting increase starts a search while the job continues to run. Even this rule has a gap. In a job on about 500 GPUs, two servers with defective internal connections slowed every step equally, so the step time was stable, but permanently too long [Zhou et al. 2026a, 9.2. Case 2: Communication Link Degradation]. Only a comparison with the expected speed, or between the servers, shows such a fault.

> **Calculation.** A slowdown of 10% for one day: 24 h × (1 − 1 ÷ 1.1) = 2.2 h

**To remember.** Count false alarms as well as detected failures. Let unambiguous signals end the job at once, let ambiguous ones wait for a confirmation, and let small slowdowns start a search and not a restart.

A detection service for all jobs of a cluster

The monitors above belong to the software of one team. A cluster with many users needs a service that works without changes to their programs.

NVIDIA published such a service as open source in 2026, under the name NVIDIA Recovery. It evaluates the output of the programs and the signals of the scheduler [NVIDIA 2026, NVIDIA Recovery, The automated recovery loop]. In a cluster with nearly 200 jobs a day, it recorded in three months about 8,550 anomalies, with a mean of 69 seconds until the detection and 94 seconds until the action [NVIDIA 2026, NVIDIA Recovery, Cost of the gap]. That is about 93 anomalies a day.

> **Calculation.** Anomalies a day: 8,550 ÷ 92 days = 93

These are the vendor’s own values. The second time does not include the allocation of servers and the loading of the checkpoint [NVIDIA 2026, NVIDIA Recovery, Cost of the gap], so it is not the duration of a restart. The post states neither from which moment the 94 seconds are counted, nor how many alarms were false, nor how large the jobs were. New installations first run in a mode in which the service only records what it would have done [NVIDIA 2026, NVIDIA Recovery, Running it: Monitor mode and the audit trail], so that engineers can compare its decisions with their own.

**To remember.** Let an automatic service only observe at first. Its false alarms then become known before they cost anything.

What the observation itself costs

A monitor runs during the whole job, whereas a failure occurs only now and then. Even a small overhead of the monitor can therefore exceed its benefit.

Detailed recording is expensive. On 8 and 32 GPUs, the profiler of PyTorch made each step 20% to 44% longer [Zhou et al. 2026a, 8.2. Runtime Overhead] when it ran continuously. The authors of the system ARGUS, who made this comparison, report less than 2% for their own recording [Zhou et al. 2026a, 8.2. Runtime Overhead]. Queries of the hardware place no load on the GPUs [Wan et al. 2025, 4.1. Proactive Real-time Checks], according to ByteDance.

Two per cent of the time is as much as 3.7 minutes for each interruption of the running example. §6 uses this comparison for the decision on a mechanism.

**To remember.** Compare the overhead of a monitor with the time that it saves. Reserve detailed recording for a suspected fault.

## 3. Localisation

**In short.** After the alarm, the team has to decide which servers may not take part in the next start. If a message names a cause, short tests confirm it within minutes. For a hang, the records of all processes are compared, and the server that behaves differently is suspected. A slow server is recognised by the fact that it waits least. If the search takes too long, it is better to remove a group of suspects, continue, and search afterwards.

The alarm says that the job has stopped, and only in some cases why. If the job starts again with the faulty server, it soon stops once more. If the search is too thorough, all other servers wait for its end. The localisation therefore has a limited purpose. It need not explain the fault, but only identify the servers that should be left out.

### Failures with and without a message

Many failures leave a clear trace, for example an error message about the memory of a certain GPU. Short tests then suffice. ByteDance examines the servers in this case with diagnostic programs for the GPUs and the network, which takes 2 to 15 minutes [Wan et al. 2025, 2.2. Observations on Training Incidents]. A test of the communication proceeds from small to large: first among the GPUs of one server, then between neighbouring servers [Jiang et al. 2024, Section 4.3 Diagnostic Tests]. The first level that fails contains the fault.

A hang leaves no such trace. All processes wait, and the first one to report a timeout is rarely the cause. Lecture 1.5 (§6) shows how the records of the processes are compared, so that the one that did not arrive becomes visible. In production, the same comparison has to be automatic. Three forms are common.

- **Comparison of the call stacks.** The call stack lists the functions in which a program currently is. After a stop, the stacks of all processes are collected and grouped, and those that differ from the rest [Deng et al. 2025 (Mycroft), Section 6.2 Integration with Other Debugging Systems] point to the fault. ByteDance describes this method (Deng et al. 2025 (Mycroft)).
- **Search for the missing record.** ByteDance lets each process record its last operation when the timeout occurs [Jiang et al. 2024, Section 5.2 3D Parallel Training Visualization]. A server whose GPU hangs writes no record, and is therefore suspected [Jiang et al. 2024, Section 5.2 3D Parallel Training Visualization]. If the program of one process took a wrong branch, its record exists but differs from the others.
- **Tracing the waiting.** Meta’s tool determines which collective blocks the job, and then which GPUs the others in it are waiting for [Salpekar et al. 2026, Section 2.3 Fast Root Cause Analysis]. It reads the records of all GPUs every 5 to 20 seconds.

For the last method there is a measurement. Meta caused about 1,500 failures in jobs of several hundred GPUs, and the tool named the correct server in 97.8% of the cases [Salpekar et al. 2026, Section 2.3 Fast Root Cause Analysis]. In the others it gave a short list that contained the server. The failures were created for the test, so the rate for natural ones may be lower. Without a tool, the search can take much longer. ByteDance describes one hang whose cause required more than 1.5 hours of manual diagnosis [Wan et al. 2025, 2.2. Observations on Training Incidents].

**To remember.** Confirm a clear message with a short test that proceeds from one server to its neighbours. After a hang, compare all processes and suspect the one that differs, and not the one that reports first.

### The slow server waits least

A slow server causes no stop, so its search has to succeed while the job is running. The obvious method is to look for the process with the longest communication time. It leads to the wrong servers.

Consider 32 servers that train eight copies of a model. Each copy is divided into four stages, with one server for each stage. In every step a copy computes for 9 seconds. Then all copies combine their gradients in an all-reduce, whose transfer takes 1 second. Now one server becomes 10% slower. The four stages of a copy work at the same time and pass their results on, so the slowest stage sets the pace. The copy therefore needs 9.9 seconds, and the seven others have to wait 0.9 seconds for it. They report 1.9 seconds for the all-reduce, while the slow copy, which arrives last, reports only 1 second.

> **Calculation.** One slow server among 32: Slow server: 9 s × 1.1 = 9.9 s of computation; The other copies wait 9.9 − 9 = 0.9 s, and then transfer for 1 s: 1.9 s in the all-reduce; The copy with the slow server waits for nobody: 1 s in the all-reduce; Every step: 9.9 + 1 = 10.9 s, or 9% longer

The seven healthy copies thus show the longest communication time, although the network has no fault. The slow copy is recognisable by the shortest time. This reveals four suspected servers. A second measurement separates them: the time of the computation alone is 9.9 seconds on one server and 9 seconds on the other three. The total step time, in contrast, is 10.9 seconds everywhere and shows only that something is wrong.

**Figure 2.** Which of 32 servers is slow? Each row is a copy of the model, and each column a stage. The copy with the slow server spends the least time in the all-reduce, because all others wait for it. *Try:* select the time of the computation, which identifies the single server. The step time is the same for all and identifies none. Then let the server hang in place of being slow. *Simplified:* one fault, equal work on all servers, and no other variation. In real measurements the values scatter, and several steps have to be averaged.

Figure 2 shows the three measurements. Meta uses the first one for its largest jobs: GPUs with a much shorter time in the collectives are usually those that delay the others [Salpekar et al. 2026, Section 2.3 Fast Root Cause Analysis]. The time of the computation has to be measured separately for this, because a clock that includes the communication also measures the waiting. If all servers compute equally fast, the network or the exchange itself is the next candidate (see Lecture 5.1 §5).

**To remember.** A slow server makes the others wait, and itself waits least. Look for the shortest time in the communication, and then for the longest time in the computation.

A wrong suspicion

A message at the right moment is not always the cause. A case from a job with more than 10,000 GPUs shows this.

Eight GPUs became slow. Their computation took 170 to 280 milliseconds, in place of 30 to 50 [Zhou et al. 2026a, 9.5. Case 5: Compute Straggler with Misleading Out-of-band Metrics]. At the same time, the monitoring of the network reported that a port of one of the affected servers was down. The operators took this for the cause and planned a repair of the network [Zhou et al. 2026a, 9.5. Case 5: Compute Straggler with Misleading Out-of-band Metrics]. However, the delay occurred only in operations without any communication, which a network fault cannot explain. After the servers had been replaced, the speed returned at once (Zhou et al. 2026a). The case is described by the developers of the tool that found the contradiction.

**To remember.** Before you accept a message as the cause, check whether it can explain the measurement. A network fault does not slow a computation that uses no network.

### Removing a group of suspects

Sometimes the comparison leads to a group and not to one server. A further search would be possible, but in the meantime the whole job stands still.

ByteDance therefore removes the whole group. In a job on 9,600 GPUs, eight servers that form a pipeline are taken out together, although usually only one or two are faulty [Wan et al. 2025, 9. Experiences and Limitations]. The job continues with others, and the removed servers are examined afterwards. The healthy ones among them return to service.

The comparison of both costs favours this method clearly. If all 2,048 servers of the running example wait 15 minutes longer for a more exact result, 512 server-hours are lost. If seven healthy servers are tested for a whole day, the loss is 168 server-hours. The calculation assumes that eight spare servers are free. With fewer, the advantage disappears (see §4).

> **Calculation.** A longer search or a larger group: 15 more minutes of search: 2,048 servers × 15 ÷ 60 = 512 server-hours; Seven healthy servers tested for a day: 7 × 24 = 168 server-hours

**To remember.** Stop the search as soon as there are enough free spare servers for all suspects. Remove them all, let the job continue, and find the faulty one afterwards.

Diagnosis by an agent

A person needs time to read the records of thousands of servers, above all at night. Reflection used an agent based on a language model for this in its run of Beam 2.0.

The agent observed the run continuously. After each stop it compared the messages of the operating system, the power consumption, the state of the connections, and the times of the processes. It diagnosed 160 of the 195 stops [Reflection 2026, Beam 2.0 post, 92.4% goodput with agentic system monitoring], or 82%. Most causes were faults of the hardware. This is the company’s own report. It does not state how many diagnoses were checked by a person, or how many were wrong.

> **Calculation.** Share of stops that the agent diagnosed: 160 ÷ 195 = 82%

**To remember.** An agent can shorten the reading of the records. Before it may remove servers by itself, the share of its wrong diagnoses has to be known.

## 4. Replacement and start-up

**In short.** Not every failure requires a new server. After a transient fault the job can continue on the same ones. If a server has to be replaced, a prepared spare server reduces the delay from many minutes to about one. How many spare servers are needed depends on the failures per day and on the time until a removed server is back. During the start-up, time is lost above all where thousands of processes repeat the same work or wait for each other.

The suspects are known, and the job could continue. In the example of §1, another 12 minutes pass before the first step, 8 for the replacement and 4 for the start-up.

### The same servers or others

The fastest replacement is none. If a connection was interrupted for a few seconds, all servers are in order afterwards, and only the programs have to be started again.

How often this suffices is not clear from the sources. ByteDance reports for 19 large jobs that 23% of the failures were resolved by a new attempt, and 33% by the direct removal of a server after a check during the run [Wan et al. 2025, 4.2. Hierarchical Stop-time Checks]. In a training on 256 GPUs, Alibaba counts 73% of the failures as transient, so that a restart resolves them [He et al. 2023, Section 1 Introduction]. The two shares must not be compared. ByteDance counts the failures that a new attempt resolved after the tests had found nothing, whereas Alibaba counts all failures that it classifies as transient. Even within one company the values vary: in two production jobs of ByteDance, the automatic removal of servers with a restart after explicit failures resolved 73% and 57% of the incidents [Wan et al. 2025, 8.1. Robustness in Real Production, ‘8.1.2. Resolve Incident’]. No value can simply be applied to another cluster.

A practical rule is therefore to test first and to try again if the tests find nothing. ByteDance assumes a transient fault in this case and restarts the job directly [Wan et al. 2025, 4.2. Hierarchical Stop-time Checks]. If the same server fails again with the same symptom, it is removed (see Lecture 5.1 §7).

An error in the program or in the data returns after every restart, on any server. The sign of this is that the job stops several times without having written a new checkpoint in between. An automatic system should then stop and call a person.

**To remember.** Test the servers briefly, and try once more on the same ones if nothing is found. If the job stops repeatedly without a new checkpoint, the cause is probably not a server, and further restarts are useless.

### Where the new server comes from

If a server has to be replaced, there are three ways, which differ in how much of the job is given up.

| Way                   | What happens                                                                     | Effect on the duration                                                                                   |
|:----------------------|:---------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------|
| New submission        | The whole job ends, returns to the queue, and receives a complete set of servers | grows with the size, 454 s with 128 servers and 768 s with 1,024 [Wan et al. 2025, Table 7] at ByteDance |
| Replacement on demand | The healthy servers stay, and one new server is prepared                         | about half of the first, according to the ratios below                                                   |
| Prepared spare server | A tested server with the installed software is already waiting                   | about one minute, estimated from the ratios below                                                        |

In all three ways the programs have to be started again. ByteDance measures the time until the job resumes, and does not state how much of the start-up is included. The third way is called warm standby in many papers. ByteDance reports that it was 10.9 times as fast as a new submission, and 5.4 times as fast as a replacement on demand [Wan et al. 2025, 8.2. Efficiency in Failure Recovery, ‘8.2.1. Swift Job Restart’]. These are averages over simulated failures and not over failures of a real run. Applied to the 768 seconds of the largest job, which were measured after changes of the program, the first ratio gives about 70 seconds. The minute assumed in §1 is thus plausible, but not measured.

> **Calculation.** Time with a prepared spare server, estimated: 768 s ÷ 10.87 = 71 s

Such a server must be more than free. It has to be tested, since a defective spare server would cause the next failure. It has to contain the software and lie within the same network. Several companies reserve such servers. At Alibaba it was 64 spare GPUs for 1,024 [Dong et al. 2024a, III-A Mitigating Error-induced Downtime].

**To remember.** Prepare everything that does not depend on the failure before it occurs: a tested server, the installed software, and a place in the network.

### The number of spare servers

The number of spare servers depends on how many servers are missing at the same time.

This number has two factors: how many servers are removed each day, and how long each is away. A removed server is examined, repaired or exchanged, and tested before it returns to the reserve. If two servers a day are removed and each is away for three days, six are missing on average. On some days it is more, because failures occur at random. A simple rule covers these fluctuations: take the average, and add three times its square root.

**The rule in the running example.** Llama 3 had 7.8 interruptions a day. Assume that half of them require another server, and that a removed server is replaced in the reserve after one day. Both values are assumptions, since the report does not contain them. Then 3.9 servers are missing on average, and ten spare servers are sufficient almost always. This is 0.5% of the 2,048 servers. If the return takes three days, 22 are needed.

> **Calculation.** Spare servers for the running example: 7.8 interruptions a day, of which half need another server: 3.9 a day; Back after one day: 3.9 servers missing on average; 3.9 + 3 × √3.9 = 10 spare servers, or 0.5% of 2,048

> **Calculation.** The same with three days: 3 × 3.88 = 11.6 servers missing on average; 11.6 + 3 × √11.6 = 22 spare servers

**Groups of suspects.** This calculation counts one removed server for each failure. §3 recommended the removal of a whole group if the search takes too long. If a group of eight leaves in addition to the 3.9 servers that are missing anyway, twelve are missing, and ten spare servers are not sufficient. A team that removes groups should therefore add one group to the reserve, which gives 18 servers, or 0.9%. This is sufficient if groups are the exception and are tested quickly. If one removal in ten concerns a group, the chance of a second one during a test of four hours is 6%, but during a test of a whole day 32%.

> **Calculation.** Reserve for groups of eight: Missing with one group: 3.9 + 8 = 12; 10 + 8 = 18 spare servers, or 0.9% of 2,048

**The benefit.** The spare servers shorten the replacement from 8 minutes to 1, for 3.9 failures a day. This saves 27 minutes, or 1.9% of the day, for 0.5% more servers. Here the reserve pays for itself almost four times, and with 18 servers twice. The result does not depend strongly on the assumed half. If a quarter of the interruptions need another server, six spare servers are sufficient, and with three quarters 13 are needed. The gain is at least three times the cost in both cases.

> **Calculation.** Do the spare servers pay?: Saved: 8 − 1 = 7 minutes × 3.9 a day = 27 minutes, or 1.9% of the day; Cost: 10 ÷ 2,048 = 0.5% of the servers

> **Calculation.** Other shares of failures that need a server: A quarter: 1.9 missing on average, 6 spare servers, or 0.3%; saved 7 × 1.9 = 14 minutes a day, or 0.9%; Three quarters: 5.8 missing on average, 13 spare servers, or 0.6%; saved 7 × 5.8 = 41 minutes a day, or 2.8%

**Figure 3.** How many servers are missing at the same time? With 3.9 removed servers a day and a return after one day, mostly two to six are missing, and ten spare servers are exceeded only 0.2% of the time. *Try:* increase the days until the return to three. Then 12 are missing on average, and during 61% of the time more than ten are missing. *Simplified:* failures are independent of each other. A fault of a switch or of the cooling, which removes many servers at once, is not covered by such a reserve.

Figure 3 shows the distribution behind the rule. ByteDance calculates in a similar way, but only with the failures of one day, and it refills the reserve continually [Wan et al. 2025, 6.2. Warm Standby Machines]. Its spare servers suffice on 99% of the days [Wan et al. 2025, 6.2. Warm Standby Machines]. For 1,024 servers the result is four [Wan et al. 2025, 8.2. Efficiency in Failure Recovery, ‘8.2.1. Swift Job Restart’], or 0.4%, whereas Alibaba’s 64 GPUs are 6% of the servers. A part of the difference follows from the size of the pool. Alibaba reserves servers for each group of 128, and a small pool needs a larger share, because random fluctuations are larger in proportion. But ByteDance plans only two servers for 128 [Wan et al. 2025, Table 5], or 1.6%. The rest of the difference is not explained in the sources.

> **Calculation.** Two published reserves: ByteDance: 4 ÷ 1,024 = 0.4%; Alibaba: 8 ÷ 128 = 6.25%

**To remember.** Multiply the servers removed per day by the days until they are back, and add three times the square root of the result. A faster return saves as many spare servers as a lower failure rate.

The formula behind the rule

The rule approximates a probability distribution, and the exact value can be computed.

If failures are independent and occur at a constant rate, the number of missing servers follows a Poisson distribution. Its mean is $m = \lambda d$, where $\lambda$ is the number of removed servers per day and $d$ the average number of days until the return. The probability that exactly $k$ servers are missing is

$$
P(k) = e^{-m}\,\frac{m^k}{k!}.
$$

Its standard deviation is $\sqrt{m}$, so the rule adds three standard deviations to the mean. The exact values for 99% are slightly lower, 9 in place of 10 for a mean of 3.9, and 20 in place of 22 for 11.6. For a mean of 1.2, 99% of the cases are covered by four servers. This corresponds to ByteDance’s four for 1,024 servers. The company starts from the daily failure rate of the single servers and a binomial distribution, which gives practically the same result for rare failures. Our mean of 1.2 is fitted to its published numbers and was not published itself.

> **Calculation.** Exact values for the spare servers: Mean 3.9: 99% of the time at most 9 are missing; 10 are exceeded 0.2% of the time; Mean 11.6: 99% of the time at most 20; Mean 1.2, as fitted to ByteDance’s numbers: 4

Real failures are not entirely independent. ByteDance adds a case in which all servers of a switch fail, with a fixed weight of 1% [Wan et al. 2025, 8.2. Efficiency in Failure Recovery, ‘8.2.1. Swift Job Restart’], to its simulation.

**To remember.** The mean number of missing servers determines the reserve. The formula holds only for independent failures, so a plan for the loss of a whole switch or rack has to be separate.

### Starting the programs and loading the state

After the replacement, thousands of programs start at the same time. The work of each one is small. The duration arises from what they do together.

In the breakdown for 8,192 GPUs in §1, the first preparation of the GPUs and programs took 40% of the start-up, the checkpoint 35%, and the connections 25% [TrainMover: An Interruption-Resilient Runtime for ML Trainin, Section 2.3 Limitation on Existing Solutions]. Three patterns occur in the published cases. The first is a central place that serves all processes one after another. ByteDance found that setting up the connections of 2,048 GPUs took 1,047 seconds [Jiang et al. 2024, Section 3.5 Collective Communication Group Initialization], because the processes registered with a single slow service and waited for all others after each group had been formed [Jiang et al. 2024, Section 3.5 Collective Communication Group Initialization]. After the correction it was less than 5 seconds [Jiang et al. 2024, Section 3.5 Collective Communication Group Initialization]. The second pattern is work that every process repeats, such as loading the same program files or compiling the same functions. The third is a storage system from which all processes read the same data at once.

Reflection reports measures against the second and the third for Beam 2.0. Program files are compiled in advance, and only one process reads the checkpoint from the storage and distributes it [Reflection 2026, Beam 2.0 post, 92.4% goodput with agentic system monitoring]. Together with a faster start of the job and shorter timeouts, they reduced the start-up of the training program by 40% [Reflection 2026, Beam 2.0 post, 92.4% goodput with agentic system monitoring] and the median recovery from 9.5 to 6.3 minutes [Reflection 2026, Beam 2.0 post, 92.4% goodput with agentic system monitoring]. The contribution of each measure is not reported.

**To remember.** Measure the start-up at full size and look for processes that wait for one place or repeat the same work. Such causes can often be removed completely.

How much of the gain of Beam 2.0 came from shorter restarts

A shorter restart is only one source of a higher effective training time, as the comparison of Beam and Beam 2.0 shows.

The effective training time increased from 76.9% to 92.4%, or by 15.5 percentage points. Of these, 9.7 points came from less repeated work [Reflection 2026, Beam 2.0 post, 92.4% goodput with agentic system monitoring], and only the rest from shorter restarts and other changes. One of these may be a different use of the cluster, since the value for Beam includes 1.7 days in which it served other purposes. The previous run had been set back to an older state nine times, and the new one never [Reflection 2026, Beam 2.0 post, 92.4% goodput with agentic system monitoring]. The median restart of Beam is given as 9.5 minutes in this comparison and as 9.7 in its own report, and the difference is not explained.

> **Calculation.** Where Beam 2.0 gained: Effective training time: 92.4 − 76.9 = 15.5 points; Less repeated work: 12.0 − 2.3 = 9.7 points, or 63% of the gain

**To remember.** Repeated work depends not only on the checkpoint interval, but also on whether a fault in the numbers is noticed before several checkpoints have been written (see Lecture 5.4).

A new program version without a complete restart

Many restarts are intended. The team corrects an error or changes a setting, and the servers are all in order.

In one of its data sets, ByteDance counted manual restarts as 17% of all incidents [Wan et al. 2025, Table 1]. For such cases its system replaces only the program, while the servers and their environment remain, a method called hot update. This took 46 to 65 seconds, compared with 454 to 768 for a new submission [Wan et al. 2025, Table 7]. Changes that are not urgent wait until the next failure [Wan et al. 2025, 6.1. In-Place Hot-Update], so that they cost no restart of their own.

**To remember.** Collect changes that are not urgent, and apply them at the next interruption. It occurs soon enough in a large job.

A slow first checkpoint after the restart

A restart can also delay work that lies after it. ByteDance observed this when the state was saved for the first time.

Before a large model can be saved, the processes have to agree which one writes which part. In one system, this and the first writing took about 15 minutes after each restart [Xue et al. 2026 (MegaScale-Omni), Section 7.4 Hyper-Scale Training Experience, ‘Communication and Checkpointing Anomalies’]. Until the first checkpoint is complete, a further failure leads back to the old state. The remedy was to store the plan and to use it again if the division of the model has not changed.

**To remember.** Include the first checkpoint in the measurement of a restart. Until it is complete, the job is not protected against the next failure.

## 5. Recovery without a full restart

**In short.** A complete restart gives up the work and the preparation of all servers, although only one has failed. Several methods keep more of the job: they repeat a single operation, restart one process, or let a group of servers leave while the others continue to train. Each covers only certain failures. The third method was tested once with 98,000 GPUs, and in a calculation of its authors it raised the effective training time from 44% to 80%, or to 72% by another reading of the test.

The methods of §2 to §4 shorten the stages, but the sequence remains the same: everything stops, and everything starts again. In the running example, 2,047 healthy servers load their state, although they had it in their memory a minute before. The methods in this section avoid a part of this.

### Three degrees of recovery

How much of the job can remain depends on what the failure has destroyed. Three degrees are common, and a system can try them in this order.

| What is repeated               | Suitable for                                             | What it requires                        | Example                                                                                      |
|:-------------------------------|:---------------------------------------------------------|:----------------------------------------|:---------------------------------------------------------------------------------------------|
| One operation                  | an interrupted connection                                | software that can repeat a transfer     | Unicron retries the operation at the same place [He et al. 2023, Section 4.2 Error Handling] |
| One process on the same server | an error that ends the program but leaves the GPU usable | a state that survives the process       | Leto, below                                                                                  |
| One group of servers           | the loss of a server                                     | several copies of the model in training | FT-HSDP, next subsection                                                                     |

Unicron, a system from Alibaba, moves to the next degree if one fails [He et al. 2023, Section 4.2 Error Handling]. The second degree profits from the fact that some faults end only the affected process, while the GPU continues to work [Kim et al. 2026a, 2.1. Hardware-Operable Failures]. The research system Leto keeps the state in the memory of the GPU and starts a new process beside it. In a test by its authors on 64 A100 GPUs, a recovery took 19 seconds, compared with 127 and 88 seconds [Kim et al. 2026a, Table 3] for two methods that load the state from the memory of other servers. Contrary to the restart in this lecture, these times include the repeated work. The test covers only failures after which the GPU remains usable, at a small scale.

**To remember.** Begin with the smallest repetition that can remove the fault, and move to the next one if it fails. Keep the full restart in working order, because the smaller ones do not cover every failure.

### A group leaves and returns

Large jobs often train several copies of the model at the same time, each on a different part of the data (see Lecture 4.1). After every step the copies combine their gradients. If one copy is missing, the average of the others is still a valid gradient, only from fewer data. The remaining copies could therefore continue.

Meta developed a method of this kind, FT-HSDP. In its largest test, 98,000 GPUs were divided into 12 groups of 8,192, and each group trained one copy [Salpekar et al. 2026, Section 6.1 Stall Time and Training Efficiency]. If a server fails, three things happen.

1.  **The groups agree who is healthy.** After a timeout of 60 seconds, they form a new connection without the failed group. If the exchange of the gradients was not completed, they repeat the step [Salpekar et al. 2026, Section 4.1 Overview, ‘Ensuring consistency after failures’].
2.  **The healthy groups continue to train.** In the meantime the failed group receives a new server and starts again.
3.  **The group returns.** It obtains the current state from a healthy group, and contributes a gradient of zero in this step [Salpekar et al. 2026, Section 4.3 Non-blocking Catch Up]. At its end all groups have the same weights.

The authors compare both methods with an estimate for a job of this size, with a failure every 18 minutes and a restart of 10 minutes. If the whole job stops, only 8 of 18 minutes remain, or 44% [Salpekar et al. 2026, Section 6.1 Stall Time and Training Efficiency]. If the other groups wait for only 3 minutes and then train with 11 of 12 groups for 7 minutes, it is 80% [Salpekar et al. 2026, Section 6.1 Stall Time and Training Efficiency].

Both values are calculated and not measured. Repeated work and checkpoints are not included. This is to the disadvantage of the new method, because its healthy groups repeat at most one step, whereas a complete restart repeats all work since the last checkpoint.

The three minutes come from the single full-size test, and the paper describes them in two ways, which lead to different results.

- **They include the return.** The summary of the test counts three minutes for the failure and the return together [Salpekar et al. 2026, Section 6.1 Stall Time and Training Efficiency]. Then the 80% are complete.
- **They cover only the failure.** The description of the test gives three minutes for detecting the failure and repeating the step [Salpekar et al. 2026, Section 6.1 Stall Time and Training Efficiency], and a further standstill of about 100 seconds when the group returned [Salpekar et al. 2026, Section 6.1 Stall Time and Training Efficiency]. Then the result is 72%. [Calculation: Meta’s calculation for 18 minutes: Whole job restarts: (18 − 10) ÷ 18 = 44%; One group leaves: (8 + 7 × 11 ÷ 12) ÷ 18 = 80%; With 100 s of standstill at its return, within the ten minutes: (8 + 5.33 × 11 ÷ 12) ÷ 18 = 72%]

Under both readings the method is far better than a complete restart. The authors named two causes that lengthened the standstill after the failure, corrected them, and expect about 1.5 minutes [Salpekar et al. 2026, Section 6.1 Stall Time and Training Efficiency] in future, but could not yet repeat the test.

**Figure 4.** Twelve groups over the 18 minutes between two failures. If the whole job restarts, no group trains for 10 minutes, and the effective training time is 44%. If one group leaves, the other eleven continue after 3 minutes, and it is 80%. *Try:* switch between the two methods. Then add the standstill of 100 seconds at the return, which the paper does not count consistently, and which reduces 80% to 72%. *Simplified:* one failure exactly every 18 minutes, no repeated work, and no second failure during the recovery.

Figure 4 shows the calculation. The method has further conditions. Each group must contain a complete state of the model, so smaller groups need more memory in total. Meta uses 10 to 20 groups as a compromise [Salpekar et al. 2026, Section 5 Implementation, ‘Reducing Memory Pressure’]. A model that occupies the whole cluster with one copy cannot use the method at all. Moreover, the number of data per step changes with each failure. Tests with models of three billion active parameters on 256 GPUs [Salpekar et al. 2026, Section 6.2 Model Accuracy] showed no loss of quality, but it is not known whether this holds for the largest models.

**To remember.** If a job trains several copies of the model, a failure needs to stop only one of them. The benefit is large when failures are frequent and the restart is long, and small in a job that rarely fails.

Pipelines that form again with fewer servers

A related question arises when no spare server is available. The healthy servers of the affected group then have no use, although each could still compute.

Oobleck, a research system, prepares several arrangements of the same model for different numbers of servers [Jang et al. 2023, 1. Introduction] before the training begins. After a failure it combines the remaining servers to new pipelines from these arrangements. The state comes from other copies of the model [Jang et al. 2023, Abstract]. If the job trains at least one copy more than the number of simultaneous failures, the state is never lost (Jang et al. 2023). The evaluation used 30 GPUs [Jang et al. 2023, 7.1. Experimental Setup], so nothing is known about large clusters.

**To remember.** Arrangements for fewer servers have to be prepared before the run. During a failure there is no time to calculate and to test them.

Spare servers that are already connected

A prepared spare server still has to load the programs and connect itself with the others. This part can also be moved before the failure.

TrainMover keeps the connections of the healthy servers and prepares those of the spare server in the background. On up to 1,024 GPUs, the training was interrupted for less than 30 seconds after an unexpected failure [TrainMover: An Interruption-Resilient Runtime for ML Trainin, Section 8.2 End-to-end Experiments]. The authors assume that the faulty server is known at once [TrainMover: An Interruption-Resilient Runtime for ML Trainin, Section 2.3 Limitation on Existing Solutions], so detection and localisation are not included. The method also requires that another server holds the current state. Otherwise the state has to be loaded from the storage.

FlashFix keeps the state of the training on spare servers, with the help of network cards that have their own processors. It needs 0.4 to 14.1 seconds, for less than 4% overhead without a failure [Chaudhry and Bhardwaj 2026, Section 1 Introduction] in the evaluation of its authors. Whether such an overhead is worthwhile depends on the number of failures, as §6 shows.

**To remember.** Such systems shorten the replacement and the start-up almost completely. Detection and localisation then determine the duration of the restart.

Jobs of reinforcement learning

In reinforcement learning the job consists of several programs. Some generate answers with the current model, and others train it with them (see Lecture 6.5 §5 for their recovery).

If the training part fails, a restart of everything also discards the unfinished answers. In Reflection’s report, the first new batch after such a restart could take more than an hour with long tasks [Reflection 2026, RL infrastructure with Ray, Making components independently recoverable]. Moreover, short answers are finished first, so the first batches have a different composition [Reflection 2026, RL infrastructure with Ray, Making components independently recoverable]. The company therefore restarts only the training part, while the other programs remain in place [Reflection 2026, RL infrastructure with Ray, Making components independently recoverable, ‘Recover the trainer while retaining the res…]. The generation pauses during the recovery, but the unfinished answers are retained [Reflection 2026, RL infrastructure with Ray, Making components independently recoverable, ‘Recover the trainer while retaining the res…].

**To remember.** In a job of several programs, restart only the one that has failed. Otherwise the refilling of the others can last longer than the restart itself.

## 6. Which stage to improve first

**In short.** Each improvement saves some minutes for every interruption, and some cost a share of the speed all the time. Which improvement saves most depends on two shares that differ between jobs: how many failures end without a message, and how many require another server. With the same times of the stages, three different improvements can come first. The restarts of one’s own job therefore have to be recorded before the decision.

The previous sections described more improvements than one team can introduce at once. The comparison requires the timeline of §1, the time between two interruptions, and the kinds of failure that occur.

### The gain and its dependence on the failures

An improvement that saves $m$ minutes for each interruption saves about $m/T$ of the time, where $T$ is the time between two interruptions. This is a share of the time that remains for training. If 80% remain, a gain of 4.8% raises it by about four points, to 84%. For large jobs, the exact form of Lecture 1.4 (§3) has to be used.

The timeline of §1 describes one particular failure: a hang, after which a server has to be replaced. Other failures do not pass through all stages at full length, so the average gain is smaller.

- **Failures with a message.** They raise an alarm after about a minute even without a monitor. The faster detection saves its 9 minutes only for the others.
- **Failures after which the same servers can be used.** They need no replacement. The spare servers save their 7 minutes only for the others, which were half of the interruptions in §4.

The localisation (4 minutes saved) and the start-up (2 minutes) are assumed to be the same for all failures.

The table applies this to the running example, with four assumptions about its failures. The largest gain in each row is in bold.

| Failures without a message | Failures that need another server | Detection | Localisation | Replacement | Start-up |
|:---------------------------|:----------------------------------|----------:|-------------:|------------:|---------:|
| all                        | all, as in §1                     | **9 min** |        4 min |       7 min |    2 min |
| all                        | half                              | **9 min** |        4 min |     3.5 min |    2 min |
| one in ten                 | all                               |   0.9 min |        4 min |   **7 min** |    2 min |
| one in ten                 | half                              |   0.9 min |    **4 min** |     3.5 min |    2 min |

The monitor falls from the first place to the last, and three of the four improvements come first in some row. All rows use the same times for the stages.

> **Calculation.** Average gain of each improvement: Detection: 9 minutes × share without a message = 9 or 0.9; Replacement: 7 minutes × share that needs another server = 7 or 3.5; All failures without a message, half need a server: average restart 23 before and 4.5 minutes after all improvements, 82% and 91% effective training time; One in ten without a message, half need a server: 14.9 and 4.5 minutes, 86% and 91%

Neither share is known for Llama 3. ByteDance reports for jobs of all sizes that explicit failures are the majority, and that more than 10% [Wan et al. 2025, 2.2. Observations on Training Incidents] are difficult to detect, which is close to the last two rows. In another cluster the shares and the times will be different.

**To remember.** Record for each restart the time of every stage, whether there was a message, and whether a server was replaced. Without these values the best first improvement cannot be determined, not even from a published timeline.

### The permanent cost

Some mechanisms have a price that has to be paid in every step: an overhead of the monitor, servers in reserve, or memory for a second state. This price is worthwhile only if it is smaller than the gain.

Suppose that the restart has already been shortened to 5 minutes, and that a further mechanism reduces it to 3. On 16,384 GPUs it saves about 1.1% of the time. If it slows every step by 2%, it costs more than it saves. On 131,072 GPUs the same two minutes are 8.6% of the time between interruptions, and the mechanism is worthwhile.

> **Calculation.** Largest useful permanent cost: 2 minutes ÷ 186 minutes = 1.1% on 16,384 GPUs; 2 minutes ÷ 23 minutes = 8.6% on 131,072 GPUs

A published recovery time in seconds is therefore not sufficient for the decision, because the overhead in the normal case and the time between failures are missing.

After the records of the restarts, the order of the following measures depends on their result:

- a monitor for the time since the last step, if many failures end without a message,
- an automatic collection of the records of all processes, if the search takes long,
- tested spare servers, if servers often have to be replaced,
- an examination of the start-up at full size, if it is long for every failure,
- groups that leave the job, if several copies are trained and the losses remain considerable after these steps.

If the repeated work has become the largest part, the checkpoint interval is the next subject (see Lecture 5.2 §2).

**To remember.** Divide the average minutes saved by the minutes between two interruptions, and compare the result with the permanent cost. The same mechanism can be worthwhile on 131,072 GPUs and a loss on 16,384.

## 7. Summary

**In short.** Measure each stage over several restarts, introduce the improvement that saves most on average at a reasonable cost, and measure again. A minute of restart costs one minute divided by the time between two interruptions.

After a failure, a synchronous job loses time in four stages until its first new step, and more afterwards. The lecture followed these stages in their order.

1.  **Detection.** A timeout alone takes many minutes. The time since the last step gives an alarm after about three steps, if the monitor knows the planned pauses. False alarms have to be counted, because each costs a complete restart and the repeated work (§2).
2.  **Localisation.** After a hang, the server that differs from all others is suspected. A slow server waits least. If a group is suspected, remove it and search afterwards (§3).
3.  **Replacement.** Try the same servers again if the tests find nothing. Otherwise a prepared spare server saves most of the delay. The number of spare servers follows from the removals per day and the days until the return (§4).
4.  **Start-up.** Look for processes that wait for one place or repeat the same work (§4).
5.  **Repeated work and the return to full speed.** The first depends on the checkpoint interval, the second has to be measured. In the one run that reports it, it cost more than the restart by our estimate (§1).
6.  **Partial recovery.** A job that trains several copies of the model can continue without one of them. This is worthwhile when failures are frequent (§5).

In the running example, the assumed improvements shorten a restart with all stages from 27 to 5 minutes and raise the effective training time from 80% to 90%. Which improvement contributes most depends on the share of failures without a message and on the share that needs another server (§6).

**To remember.** Measure first: the time of each stage, the share of failures without a message, and the share that needs another server. Then compare the average minutes that an improvement saves with its permanent cost.

## 8. Open questions

- **How long is each stage in a very large run?** We found no report that gives all stages for the same interruptions of a job on tens of thousands of GPUs. The published breakdowns omit the detection, combine several stages, or come from single tests.
- **How often are automatic decisions wrong?** Reports state how fast a system reacts, and rarely how many healthy jobs it ended or how many healthy servers it removed. Without these numbers the sensitivity of an alarm cannot be chosen well.
- **How common is a slow return to full speed?** One run lost more time in this phase than in the restarts, by our estimate. Whether others have the same loss without reporting it is unknown.
- **Does a changing number of groups harm the quality of a large model?** The published test used small models and 256 GPUs. A complete large run with groups that leave and return has not been described in the sources that we read.

## 9. Check yourself

**Explain**

1.  One server of 2,048 fails. Why does this cost minutes on all others, even if a spare server is available?
2.  A monitor raises an alarm when no step has finished for three step times. It sounds every 15 minutes, although the job runs well. What is the probable reason?

**Estimate**

3.  A job on 4,096 GPUs is interrupted every 744 minutes. Detection takes 10 minutes, localisation 20, replacement 6, and start-up 4. The checkpoint interval is 30 minutes. What share of the time is lost through each interruption? What does it become if the localisation takes only 2 minutes?
4.  Two servers a day are removed from a job, and each is back after two days. How many spare servers do you plan?

**Diagnose**

5.  Most servers report a long time in the all-reduce, and four servers of one pipeline report a short time. Which servers do you examine, and with which measurement?
6.  A team reports a median restart of 6 minutes, but its job reaches much less of its planned progress than the number of restarts explains. What was probably not measured?

**Decide**

7.  After a hang, your tool names a group of eight servers. A more exact search would take 20 minutes. Ten spare servers are available, and the job uses 1,000 servers. What do you do?
8.  A job of eight groups fails every 60 minutes, and a complete restart takes 12 minutes. With a new method, the other groups wait only 2 minutes and then continue, while the failed group needs the remaining 10. The method makes every step 5% slower. Is it worthwhile?
9.  In another job, three of ten failures end without a message, and one in four needs another server. The times of the stages are those of §1. Which improvement do you introduce first?

Answers

1.  All servers need the result of every other one in each step, so they wait. They also have to wait until the failure is noticed and the server is found, and in a complete restart all programs start again and load the state. The spare server shortens only the replacement (§1).
2.  A checkpoint probably stalls the job for more than three steps. The monitor has to know this pause, or the limit has to be longer while the state is being saved (§2).
3.  The restart takes 40 minutes, and 15 minutes of work are repeated on average. Together this is 55 of 744 minutes, or 7.4%. With a localisation of 2 minutes it is 5.0%. The simple division is sufficient, because the loss is small compared with the time between interruptions (§1). [Calculation: Exercise 3: 10 + 20 + 6 + 4 = 40 minutes of restart, + 15 minutes of repeated work = 55 minutes; 55 ÷ 744 = 7.4%; Localisation in 2 minutes: 37 ÷ 744 = 5.0%]
4.  Four servers are missing on average. Four plus three times its square root is ten. The exact calculation gives nine for 99% of the time (§4). [Calculation: Exercise 4: 2 a day × 2 days = 4 servers missing on average; 4 + 3 × √4 = 10 spare servers; Exact: 99% of the time at most 9]
5.  The four with the short time, because the others wait for them. Compare the time of the computation alone on these four servers. If it is equal, examine their connections (§3).
6.  The time after the first step. The job may have been slow for a long time after each restart, or it may have repeated much work because of old checkpoints. Examine the step times after each restart and the age of the checkpoints (§1).
7.  Remove all eight, because ten spare servers are available. The search would cost 1,000 servers 20 minutes, or 333 server-hours, whereas seven healthy servers tested for a day cost 168. Only two spare servers remain, so test the eight quickly and return the healthy ones (§3, §4).
8.  With complete restarts, 48 of 60 minutes remain, or 80%. With the method it is 95% before its overhead and 90% with it. It is worthwhile. If the job failed only every ten hours, the restarts would cost 2%, and the overhead of 5% would be larger than the gain (§5, §6). [Calculation: Exercise 8: Whole job: (60 − 12) ÷ 60 = 80%; Groups: (48 + 10 × 7 ÷ 8) ÷ 60 = 95%; With steps that take 5% longer: 94.6% ÷ 1.05 = 90%]
9.  The localisation. The monitor saves 9 minutes in 30% of the failures, or 2.7 on average. The spare servers save 7 minutes in 25%, or 1.8. The localisation saves 4 minutes in every failure, and the start-up 2 (§6). [Calculation: Exercise 9: Detection: 0.3 × 9 = 2.7 minutes; Localisation: 4 minutes; Replacement: 0.25 × 7 = 1.8 minutes; Start-up: 2 minutes]

## 10. Limits of the evidence

**In short.** The operators describe their own systems, with different definitions and without a common comparison. Several recent methods were tested only on small clusters. The timeline of this lecture uses assumed times that agree in size with published ones.

Four limitations are the most important.

- **The times of the timeline are assumed.** They are of the size that single reports state, but no source reports them together. The values of 80% and 90% for the running example are therefore calculations, and not results of Llama 3.
- **Developers evaluate their own systems.** This holds for nearly all values in this lecture, among them those of ByteDance, Alibaba, Meta, Reflection, and NVIDIA. Failed approaches and false alarms are seldom reported.
- **Large scale is often calculated or simulated.** Meta’s 44% is calculated from an estimated failure rate and a restart of 10 minutes, and its 80% uses the standstill in one test. ByteDance’s gain from spare servers is an average over simulated failures. Leto, FlashFix, and Oobleck were tested on small clusters.
- **Causes are mixed.** At Alibaba, the lost time fell while the rate of errors also fell. At Reflection, four measures were introduced together. The effect of a single one cannot be derived from such reports.

Descriptions without a coloured underline are common engineering knowledge or our own summary.

**To remember.** Use the published times to judge whether a value is plausible. For a decision about your own cluster, measure your own restarts.

Table of evidence

| Result                                                              | Source                                                                    | Setting                                                    | Kind                   |
|:--------------------------------------------------------------------|:--------------------------------------------------------------------------|:-----------------------------------------------------------|:-----------------------|
| Interruptions of Llama 3                                            | Llama 3 report (Grattafiori et al. 2024)                                  | 16,384 GPUs, 54 days                                       | technical report, 2024 |
| Stages of a recovery, limit of three steps, degrees of recovery     | Unicron, Alibaba (He et al. 2023)                                         | 256 GPUs in the example                                    | preprint, 2023         |
| Stages of a restart                                                 | TrainMover (TrainMover: An Interruption-Resilient Runtime for ML Trainin) | 8,192 GPUs, one cloud provider. Own method on up to 1,024  | paper, 2026            |
| Restarts and slow return                                            | Beam, Reflection (Team et al. 2026c)                                      | 6,144 GPUs, 103 recoveries                                 | technical report, 2026 |
| Shorter restarts, diagnosis by an agent                             | Beam 2.0, Reflection (Reflection 2026, Beam 2.0 post)                     | one run                                                    | company post, 2026     |
| Loss before and after automatic diagnosis                           | C4, Alibaba (Dong et al. 2024a)                                           | one job on 2,400 GPUs                                      | paper, 2024            |
| Detection, removal of groups, spare servers, hot update             | ByteRobust, ByteDance (Wan et al. 2025)                                   | jobs on 9,600 GPUs. Replacement partly simulated           | paper, 2025            |
| Average time for detection and tests, traffic as a signal, start-up | MegaScale, ByteDance (Jiang et al. 2024)                                  | more than 10,000 GPUs. Setting up the connections at 2,048 | paper, 2024            |
| Progress inside the communication                                   | Mycroft, ByteDance (Deng et al. 2025 (Mycroft))                           | statistics from production                                 | paper, 2025            |
| Localisation tool, stages at large scale, groups that leave         | FT-HSDP, Meta (Salpekar et al. 2026)                                      | jobs of hundreds of GPUs, and one test on 98,000           | preprint, 2026         |
| Slow servers, overhead of recording                                 | ARGUS (Zhou et al. 2026a)                                                 | cases from production. Overhead on 8 and 32 GPUs           | preprint, 2026         |
| Detection service                                                   | NVIDIA (NVIDIA 2026, NVIDIA Recovery)                                     | one cluster, three months                                  | vendor’s post, 2026    |
| Restart of a process                                                | Leto (Kim et al. 2026a)                                                   | 64 GPUs in the comparison                                  | preprint, 2026         |
| State on spare servers                                              | FlashFix (Chaudhry and Bhardwaj 2026)                                     | small cluster                                              | preprint, 2026         |
| Prepared arrangements                                               | Oobleck (Jang et al. 2023)                                                | 30 GPUs                                                    | paper, 2023            |

## Further reading

- Wan et al., *ByteRobust* (2025): a complete system for production, from the queries of the hardware to the spare servers, with statistics of its failures (Wan et al. 2025).
- Jiang et al., *MegaScale* (2024), §4 to §6: the experience with jobs on more than 10,000 GPUs, including the timeout and the slow start-up (Jiang et al. 2024).
- Salpekar et al., *Training LLMs with Fault Tolerant HSDP on 100,000 GPUs* (2026): the stages of a restart at very large scale, and groups that leave and return (Salpekar et al. 2026).
- Reflection AI, *Beam* (2026), §6: one of the few reports that measure the time after the first step (Team et al. 2026c).
- Lao et al., *TrainMover* (2026): a breakdown of the start-up, and connections prepared in advance (TrainMover: An Interruption-Resilient Runtime for ML Trainin).

## References

- Chaudhry and Bhardwaj 2026. FlashFix: Live Failure Recovery for Distributed Training via Node Hot-Swapping. https://arxiv.org/abs/2612.24905
- Deng et al. 2025 (Mycroft). Mycroft: Tracing Dependencies in Collective Communication Towards Reliable LLM Training. https://geraldleizhang.com/publications/Mycroft_SOSP25.pdf
- Dong et al. 2024a. Enhancing Large-Scale AI Training Efficiency: The C4 Solution for Real-Time Anomaly Detection and Communication Optimization. https://arxiv.org/abs/2406.04594
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- He et al. 2023. Unicron: Economizing Self-Healing LLM Training at Scale. https://arxiv.org/abs/2401.00134
- Jang et al. 2023. Oobleck: Resilient Distributed Training of Large Models Using Pipeline Templates. https://arxiv.org/abs/2309.08125
- Jiang et al. 2024. MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs. https://arxiv.org/abs/2402.15627
- Kim et al. 2026a. Leto: Fast In-Place Recovery for LLM Training on Surviving Hardware. https://arxiv.org/abs/2610.00687
- NVIDIA 2026, NVIDIA Recovery. Keep Distributed Training Running with Automated Workload Recovery. https://developer.nvidia.com/blog/keep-distributed-training-running-with-automated-workload-recovery/
- Reflection 2026, Beam 2.0 post. Pretraining Beam 2.0. https://reflection.ai/blog/pretraining-beam2
- Reflection 2026, RL infrastructure with Ray. Building and scaling Beam 1.0's RL infrastructure with Ray. https://reflection.ai/blog/scaling-beam-RL-infra-ray
- Salpekar et al. 2026. Training LLMs with Fault Tolerant HSDP on 100,000 GPUs. https://arxiv.org/abs/2602.00277
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- TrainMover: An Interruption-Resilient Runtime for ML Trainin. TrainMover: An Interruption-Resilient Runtime for ML Training. https://www.usenix.org/system/files/osdi26-lao.pdf
- Wan et al. 2025. Robust LLM Training Infrastructure at ByteDance. https://arxiv.org/abs/2509.16293
- Xue et al. 2026 (MegaScale-Omni). MegaScale-Omni: A Hyper-Scale, Workload-Resilient System for MultiModal LLM Training in Production. https://arxiv.org/abs/2605.08962
- Zhou et al. 2026a. ARGUS: Production-Scale Tracing and Performance Diagnosis for over 10,000-GPU Clusters. https://arxiv.org/abs/2606.20374
