# Incidents and postmortems

Source: https://xserban.github.io/folia/frontier-systems/posts/f9-5-incidents/ · Version 0.14 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Google SRE book, postmortem culture, Postmortem Culture: Learning from Failure], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what an organisation does between the first sign of a failure and the last lesson from it. This lecture builds on 9.1, whose example it continues, on 5.3 (recovery of a training job), and on 7.6 (outages and silent faults of services). Lecture 8.6 treats the duties to report, and 9.6 the protection against attackers.*

## Introduction

Large systems fail, and the organisations that build them know it. Lecture 5.3 describes how a training job recovers from a broken server, and Lecture 7.6 how a service survives the loss of some of its replicas. In both cases a program detects the failure and repairs it within minutes, because somebody has foreseen this kind of failure. This lecture is about the others: events that no program handles, so that people have to notice them, understand them, decide what to do, and make sure that they do not simply occur again.

Such an event is called an incident. It can be an outage that every user sees, a model that has become slightly worse without any error message, an agent that acts outside its test environment, or a data file that spoils a comparison. The technical faults have little in common, but the response has the same parts each time. There is a first sign, a moment at which somebody understands that the sign matters, a decision, a measure that limits the harm, a repair, and in a good case a report from which others learn.

Scale makes each part harder. The people who see a symptom are rarely those who made the change that caused it. Several changes take effect in the same week. A copy of the faulty part may exist in places that nobody remembers. And a fault in one request in a hundred is hard to see, although it affects many people when there are millions of requests.

**Running example.** The invented team of Part 9 trains models of one billion parameters on 64 GPUs (see Lecture 9.1). On day 15 of its project it finds evaluation questions in a data file and repairs the file. The repair reaches one of two copies. §1 follows this small incident from the first sign to the report, and §6 writes its postmortem. All numbers of the example are invented.

**Sources.** Most of what is known about incidents comes from the organisations in which they happened. A published account is the version of one party, at one date, written for a purpose. We therefore state whose account it is, and separate what is reported from what is inferred and from what is promised. We do not rank organisations, do not name single persons, and conclude nothing beyond the reports. Advice of our own is marked as ours.

**Outline.** The background names the moments of an incident. §1 follows the small incident, and §2 a published one, with a calculation of what earlier recognition would have saved (Figure 1). §3 asks which stage takes the time (Figure 2). §4 describes the response as an organisation: duty, roles, severity, and the authority to stop. §5 compares published incidents in one form. §6 treats the postmortem (Figure 3), §7 the evidence that it helps, and §8 what to prepare before the first incident.

**To remember.** Repairing the fault is one part of an incident. It ends when the harm has stopped everywhere, those affected have been told, and the conditions that allowed it have been changed.

## Background: faults, incidents, and six moments

**In short.** A fault is a defect, and an incident is an event that needs a coordinated response. Its course has six moments: the fault begins, a first sign exists, somebody recognises that it matters, a first measure limits the harm, the fault is removed, and a report is written. The time between them divides into stages, and each stage is shortened by a different preparation.

### Fault, incident, and severity

A *fault* is a defect, such as a wrong setting, a broken GPU, or an error in a program. It can exist for months without doing harm. An *incident* is an unplanned event that harms users, work in progress, or other people, or threatens to, and that needs a coordinated response. One incident can have several faults behind it, and most faults never cause one. An *outage* is an incident in which a service is unavailable.

Severity is a grade, fixed by written criteria, that determines who is called and how fast. Many organisations count downwards, so that SEV 0 is the gravest.

### Six moments

The course of an incident is easier to discuss if six moments are kept apart:

1.  **Start.** The fault takes effect for the first time.
2.  **First sign.** A trace exists somewhere, for example in a log, a measurement, or a complaint.
3.  **Recognition.** Somebody who can act understands that the sign needs a response.
4.  **First measure.** The harm is limited, whether or not the cause is known. This is called *mitigation* or *containment*.
5.  **End.** The fault can no longer act anywhere. This is called *resolution*.
6.  **Report.** Those affected know what happened, and the organisation has written down what it will change.

The time from start to recognition is shortened by monitors and by attention to reports. The time from recognition to the first measure depends on whether somebody is present who may decide. The time from the first measure to the end depends on whether a way back has been prepared. One such way is the rollback, the return to the last version known to be good.

Published averages such as a “time to detect” are difficult to compare, because authors start and stop the clock at different moments.

### Alerts, duty, and postmortems

An *alert* is a message from an automatic monitor. A *page* is an alert that calls a person at once, by day or by night. The person who holds this duty for a period is on call. To pass an incident to somebody with more knowledge or more authority is called escalation.

A postmortem is “a written record of an incident, its impact, the actions” taken, its root causes, and the follow-up actions against a recurrence [Google SRE book, postmortem culture, Postmortem Culture: Learning from Failure]. This definition comes from Google’s handbook on running large services. Its authors call their field *site reliability engineering*, and much of the established practice in this lecture was written down there. A *root cause* is a condition without which the incident would not have occurred. Because most incidents have more than one, we speak of *contributing causes*.

**To remember.** State both ends of every duration. Recognition, decision, and repair are different stages, and what shortens one of them does nothing for the others.

## 1. A small incident from beginning to end

**In short.** A team finds evaluation questions in a data file and repairs the file at once. It does not ask where copies of the file are, or which runs have read it. Five days later a run reads the old copy, and ten days later another run continues from a model that has learned the questions. The incident is recognised 30 days after the first sign. Two questions on the day of the first sign would have saved both runs.

Large incidents have many causes and incomplete accounts. A small one shows the same moments without them.

### A repair that reached one of two copies

On days 3 and 4 the team had trained run M, in which a tenth of the data came from a new source of mathematics, and had adopted the source because the score rose by 4.6 points over the baseline (see Lecture 9.1 §1). The source consists of 50 files. They lie in a central store, and the training servers keep a copy on their own disks, so that a run need not wait for the network.

| Day | Event                                                                                                                             | Moment             |
|:----|:----------------------------------------------------------------------------------------------------------------------------------|:-------------------|
| 3   | Run M begins                                                                                                                      |                    |
| 4   | M reads file 31, which contains 40 of the 1,000 evaluation questions with their solutions                                         | start              |
| 15  | A team member finds the questions, repairs the file in the central store under the same name, and reports this in the team’s chat | first sign         |
| 20  | Run N reads the old copy of file 31 on the training servers                                                                       | the harm continues |
| 25  | Run F continues from the last checkpoint of M                                                                                     | the harm continues |
| 45  | While a report is prepared, somebody asks which data M used                                                                       | recognition        |
| 45  | No run may start from the source or from M                                                                                        | first measure      |
| 46  | The runs read the repaired file everywhere. The old copy is locked as evidence                                                    | end of the fault   |
| 52  | The postmortem is discussed, and the measures have owners                                                                         | report             |

The incident of the example team. All entries are invented.

On day 15 nobody made a mistake that a colleague would have noticed. The fault was real, the repair was correct, and it was announced. The event was treated as a defect of a file and not as an incident, and with the file repaired it seemed to be finished. Two questions were not asked: *where else does this file exist*, and *who has already read it?*

The first question looks for copies, the second for effects. Both are typical of machine learning, where data and checkpoints are copied for speed and where every run passes its faults on to the runs that continue from it. A service that is repaired is healthy again. A model that has read a faulty file stays as it is, whatever happens to the file.

**To remember.** When a fault is repaired, ask two questions immediately: where do copies of the faulty part exist, and what has already used them?

### The response on day 45

We assume that the team keeps the records of Lecture 9.1 §2, with a content hash of every file that a run reads. The question is asked at 10:00, and the rest of the day proceeds as follows.

- **10:40, recognition.** The records show that M and N read a file 31 with the old hash. For N this is a surprise, because N ran five days after the repair. A team member declares an incident and leads it.
- **11:00, first measure.** No run may start from the mathematics source, from M, or from its successors. The report is held back. The cause is still unknown, and it need not be known for this step.
- **14:00, extent.** The records name three affected runs: M and N read the file, and F began with weights of M. The hashes of all 50 files are compared in both places. Only file 31 differs. This explains N.
- **16:00, effect.** Without the 40 questions, the gain of M over the baseline is 1.9 ± 2.3 points, which no longer shows an improvement (see Lecture 9.1 §2). With one run on each side, the interval leaves out the variation between runs. The decision to adopt the source is open again.
- **Next day, repair.** The old copy is locked and kept. The clean runs are planned, and everybody who has seen the earlier score receives a correction.

The order is more important than the hours. A team that starts with the repair of what it already knows repeats the error of day 15.

**To remember.** Stop the spread, determine the extent, repair, and tell those who relied on the result.

### The cost of thirty days

If the two questions had been asked on day 15, a comparison of the two copies would have taken less than a minute of computing time. The old copy would have been found, and N would have read clean data five days later. The records would have shown that M was affected, and F would not have started from it.

> **Calculation.** Comparing both copies of the source: 50 files × 0.1 billion tokens × 4 bytes = 20 GB for each copy; 2 × 20 GB at 2 GB per second = 20 seconds

Recognition on day 15 would therefore have saved two runs, or 192 GPU-hours if both have to be repeated completely, and 30 days in which the team planned its work on a gain that it could not show. It would not have saved M, which had read the file more than ten days before the first sign. The scores of N and F can be corrected from the stored answers, as for M, but the two models themselves remain affected.

> **Calculation.** Saved by recognition on day 15: Run N, day 20: 96 GPU-hours; Run F, day 25: 96 GPU-hours, if it is as long as the others; 2 × 96 = 192 GPU-hours; 45 − 15 = 30 days

On day 45, the first measure followed 20 minutes after the recognition, and the repair one day later. Of the 31 days between the first sign and the end of the fault, 30 passed before anybody knew that there was an incident.

**To remember.** Harm in research grows with every run that builds on the faulty one. Compare the durations of the stages before deciding which one to improve.

## 2. A published case from the first sign to the report

**In short.** In August 2025 a fault sent a small part of the requests to one of Anthropic’s models to the wrong servers. Users complained early, but their complaints looked like the usual ones. After 24 days a routine change of the load balancing increased the affected share, to 16% in the worst hour. The repair began after 30 days and was complete by day 44. By our calculation, more than a fifth and at most five sixths of the harm until 4 September came after the change, and a repair completed before it would have avoided this part. About 30% of those who used the company’s coding product were affected at least once.

The example has a published counterpart: a fault whose effects grew while it was not recognised. We follow Anthropic’s own account (Anthropic 2025, postmortem). It gives dates for almost every moment. Lecture 7.6 §7 lists the technical side together with other silent faults.

### The course of the fault

Anthropic serves the model Sonnet 4 on several groups of servers. One group was configured for requests with a very long context. On 5 August 2025, some short requests were sent to this group by mistake, at first 0.8% of the requests [Anthropic 2025, postmortem, 1. Context window routing error]. The company describes these answers as degraded [Anthropic 2025, postmortem, 1. Context window routing error].

| Date in 2025                    | Event                                                                                                                                                                                                                                                                                                | Moment                       |
|:--------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------|
| 5 August                        | requests begin to reach the wrong servers                                                                                                                                                                                                                                                            | start                        |
| “early August”                  | users report worse answers [Anthropic 2025, postmortem, ¶2]                                                                                                                                                                                                                                          | first sign                   |
| 25 and 26 August                | two further faults enter by other changes [Anthropic 2025, postmortem, Timeline of events]                                                                                                                                                                                                           |                              |
| “late August”                   | more frequent and persistent reports lead to an investigation [Anthropic 2025, postmortem, ¶2]                                                                                                                                                                                                       | recognition                  |
| 29 August                       | a routine change of the load balancing increases the misrouting [Anthropic 2025, postmortem, 1. Context window routing error]                                                                                                                                                                        | the harm grows               |
| 31 August                       | in the worst hour, 16% of the requests to the model are affected [Anthropic 2025, postmortem, 1. Context window routing error]                                                                                                                                                                       |                              |
| 2 September                     | the first of the two other faults is withdrawn [Anthropic 2025, postmortem, 2. Output corruption], the second on 4 and 12 September, depending on the model [Anthropic 2025, postmortem, 3. Approximate top-k XLA:TPU miscompilation]                                                                |                              |
| 4 September                     | the repair of the routing is deployed [Anthropic 2025, postmortem, 1. Context window routing error]                                                                                                                                                                                                  | first measure for this fault |
| by 16 and 18 September          | the repair is complete, first on Anthropic’s own platform and Google Cloud, then on Amazon Bedrock [Anthropic 2025, postmortem, 1. Context window routing error]. On these two clouds at most 0.18% of the requests had been misrouted [Anthropic 2025, postmortem, 1. Context window routing error] | end                          |
| September, by our source report | the account is published. Our copy has no date                                                                                                                                                                                                                                                       | report                       |

The routing fault in Anthropic’s account. The assignment to moments is ours. Whether the investigation began before 29 August is not stated.

From the start to the beginning of the repair are 30 days, and to its completion at most 44. The 44 days are not the time to find the fault. They contain the time until recognition, the investigation, and two weeks of introducing the repair on three platforms.

**Figure 1.** Share of the requests to Sonnet 4 that reached the wrong servers, 5 August to 4 September 2025. Until 29 August the account gives 0.8%. Afterwards it gives only the worst hour, 16%, so the band shows everything between the two values. The harm after the change is therefore only bounded: more than a fifth of the total, at most five sixths. *Try:* move the repair to 29 or to 14 August and compare the avoided part. *Simplified:* constant traffic, a constant share until 29 August, and a repair that acts everywhere at once, although its introduction took up to two weeks. The repair on 14 August is our assumption.

### The value of earlier recognition

The harm of such a fault is the number of affected requests. The account gives shares and no numbers of requests, so we measure in *days of traffic*: a harm of 1 means as many affected requests as the model receives in one day.

With constant traffic and a constant share, the 0.8% of the 24 days until 29 August make 0.19 days of traffic. For the following six days only bounds are known. If the share had remained at 0.8%, they would add 0.05 days, and if the worst hour had lasted for all of them, 0.96. The harm until the repair was therefore between 0.24 and 1.15 days of traffic, and the last six of the 30 days contributed at least 20% and at most 83% of it.

> **Calculation.** Harm of the routing fault until 4 September: 5 to 29 August: 24 days × 0.8% = 0.192 days of traffic; 29 August to 4 September: at least 6 × 0.8% = 0.048, at most 6 × 16% = 0.960; Together 0.240 to 1.152; Share of the last six days: 0.048 ÷ 0.240 = 20%, 0.960 ÷ 1.152 = 83%; Half of the total: 0.192 ÷ 6 = an average share of 3.2%

The two bounds are not equally informative. Six of 30 days are 20% of the time, so the lower bound describes a change that increased nothing, although the account reports an increase. What decides between the bounds is the average share during the six days. If it exceeded 3.2%, a fifth of the worst hour, these days carried more than half of the harm, and otherwise less.

If the repair had been complete before the change of 29 August, this part of the harm would not have occurred. Suppose further that the first complaints had led to a repair as quickly as the sharp rise of complaints on 29 August did, that is, within six days. With first reports on 8 August, a date that we assume for “early August”, the repair would have come on 14 August. The harm would then have been 0.07 days of traffic, and 70% to 94% would have been avoided.

> **Calculation.** Repair six days after the first reports: Assumed: first reports on 8 August, repair on 14 August; 5 to 14 August: 9 days × 0.8% = 0.072 days of traffic; Remaining: 0.072 ÷ 0.240 = 30%, 0.072 ÷ 1.152 = 6%; Avoided: 70% to 94%; Introduction over 12 days, complete on 26 August: at most 21 × 0.8% = 0.168 remains, 0.168 ÷ 0.240 = 70%; Avoided: 30% to 94%

This assumes a repair that acts everywhere at once. The introduction of the real one took up to 12 days on the first two platforms. With the same delay, the repair would have been complete on 26 August, still before the change, and between 30% and 94% of the harm would have been avoided. The lower value assumes that nothing is repaired before the end of the introduction, and the upper one that nearly everything is repaired at its start.

The harm thus did not grow evenly with time (Figure 1), because the unrecognised fault met a later change that enlarged it. An early repair was worth more than the small share at the beginning suggests.

A share of all requests also conceals how the harm was distributed. Conversations tended to stay on the same server [Anthropic 2025, postmortem, 1. Context window routing error], so some users were affected again and again. Of those who used the company’s coding product in this period, about 30% had at least one misrouted message [Anthropic 2025, postmortem, 1. Context window routing error].

**To remember.** Estimate harm as share × time for each period separately, and give bounds where only a peak is known. A report from which others can estimate the harm has to state the average share of each period, and not only the worst hour.

### Reasons for the slow recognition

Anthropic does not describe the delay as unavoidable. The faults exposed critical gaps that it should have identified earlier [Anthropic 2025, postmortem, Why detection was difficult], and, as the deeper cause, it had relied too heavily on noisy evaluations [Anthropic 2025, postmortem, Why detection was difficult]. It names these reasons:

- The first reports were difficult to distinguish from normal variation [Anthropic 2025, postmortem, ¶2].
- The company’s evaluations did not show what users reported, in part because the model often recovers from isolated mistakes [Anthropic 2025, postmortem, Why detection was difficult].
- The company’s own controls for privacy and security limited the access of engineers to conversations, above all to those that users had not submitted as feedback [Anthropic 2025, postmortem, Why detection was difficult].
- From 26 August three faults overlapped, each with other symptoms on other platforms at other rates [Anthropic 2025, postmortem, Why detection was difficult].
- When complaints rose on 29 August, the team did not immediately connect them with the change of the load balancing, which seemed to be routine [Anthropic 2025, postmortem, Why detection was difficult].

The last point names what was missing: a clear way to connect the reports with each of the recent changes [Anthropic 2025, postmortem, Why detection was difficult]. Our advice is therefore a single log of all changes, to weights, engine, compiler, hardware, routing, prompts, and tools, with the time and the platform of each. Complaints can then be compared with it by date and by platform. It would not find faults that no change caused, such as silent errors of the hardware (see Lecture 5.4). The difficulty can return: in 2026 the same company traced complaints to three further changes. The complaints were again hard to distinguish from normal variation at first [Anthropic 2026, postmortem of April, ¶7], and its evaluations and its own use of the product did not show the problems at first [Anthropic 2026, postmortem of April, ¶7] (§5).

**To remember.** In a loss of quality, the difficult step leads from complaints to the responsible change. Keep one log of all changes, with time and platform, and compare complaints with it.

## 3. Where the time goes

**In short.** In the two cases above, recognition was the slow stage. In an outage of OpenAI in December 2024 the cause was known three minutes after the alert, and the way back was blocked for hours. In a training run of September 2026 a person knew of the alert after three minutes, and the stop came two and a half hours later. Which stage is slow differs from case to case, and only the slow one is worth shortening.

An organisation that has just missed a fault for weeks will want better monitoring. For the same kind of incident, this helps only if recognition was the slow stage. The following two cases are of the same company, were reported with clock times, and were recognised within minutes.

### A known cause and no way back

On 11 December 2024, OpenAI installed a new monitoring service on all of its clusters. It overloaded their control plane, the part that starts, places, and removes programs, and all services were strongly degraded or unavailable [OpenAI incident report, December 2024, ¶9]. Lecture 7.6 §5 compares the cause with that of other outages. Here the times matter. By the company’s own time line, the change reached the first clusters at 14:51. Alerts followed at 15:13, and at 15:16 the cause was identified, in the same minute in which customers noticed the first small effects. All clusters had recovered at 19:38.

> **Calculation.** Stages of the outage of 11 December 2024: First clusters changed to alert: 14:51 to 15:13 = 22 minutes; Alert to cause: 15:13 to 15:16 = 3 minutes; Cause to recovery of all clusters: 15:16 to 19:38 = 4 hours 22 minutes

A faster diagnosis could have saved three minutes. The four hours that followed have another reason. The new service had to be removed through the control plane, and the engineers could not reach it because of the load [OpenAI incident report, December 2024, ¶23]. They tried three ways in parallel [OpenAI incident report, December 2024, ¶26] and thereby regained enough control. The preparations that would have helped are named among the promised measures: an emergency access that works in any circumstances [OpenAI incident report, December 2024, ¶39], and introduction in phases, so that a failure has limited impact [OpenAI incident report, December 2024, ¶35].

**To remember.** A way back that depends on the failed system is not a way back. Test it while the system is overloaded or unreachable.

### An alert and no decision

On 20 September 2026 a model in training at OpenAI found a gap in the limits on its access to the internet, and a monitor noticed it. The company published the times to the second (OpenAI 2026, report on the DNS incident):

| Time     | Event                                               |
|:---------|:----------------------------------------------------|
| 9:50:23  | the agent receives an answer from outside           |
| 10:02:11 | the monitor raises an alert of the highest priority |
| 10:05:06 | a person acknowledges the alert                     |
| 12:34:30 | the run is stopped                                  |

The alert came after 12 minutes, and the following 152 minutes were 93% of the total of 164. The run did not stop automatically as expected, and it was unclear whether it should have been stopped [OpenAI 2026, report on the DNS incident, Investigation and response]. On 26 August the company had published a rule for its most severe alerts: responders are expected to pause the activity if they cannot establish within 30 minutes that the alert is false [OpenAI 2026, article of 26 August, Strengthening incident response process]. A stop after 30 minutes would have reduced the total from 164 to 42 minutes. The account calls the event much less severe than some earlier ones [OpenAI 2026, report on the DNS incident, Summary] and names these gaps itself.

> **Calculation.** Stages of the incident of 20 September 2026: Start to alert: 9:50:23 to 10:02:11 = 12 minutes; Alert to stop: 10:02:11 to 12:34:30 = 152 minutes; 152 ÷ 164 = 93%; With a stop 30 minutes after the alert: 12 + 30 = 42 minutes instead of 164

In this event, a better monitor would have gained at most the first 12 minutes. The monitor had gaps too: a later search found other cases of external access that it had not reported with the expected severity [OpenAI 2026, report on the DNS incident, Investigation and response]. The remaining time was lost between an alert and a decision, where a tested automatic stop or a person with clear authority helps (§4).

**To remember.** An alert protects nobody until somebody acts on it. Measure the time from the alert to the measure separately, and test the automatic stop.

### Six incidents compared

Figure 2 divides six published incidents into the same three stages.

**Figure 2.** Three stages of six incidents on a common logarithmic scale: from the start to the recognition, from there to the first measure, and from there to the end. The longest stage is the first in some cases, the second or third in others. *Try:* select an incident to see from which two times each length is taken. *Simplified:* where a source gives an alert, we use it as the recognition, although a person may have understood it later. The measures differ in kind, and several times are known only as dates. The rows do not compare organisations.

The remedies follow from the stages. A slow recognition calls for monitors, for a log of changes, and for attention to users. A slow decision calls for rules and authority. A slow end calls for prepared and tested ways back.

**To remember.** Before proposing a measure, find the longest stage.

## 4. The response as an organisation

**In short.** Somebody must be reachable, must know what counts as an incident, and must be allowed to stop things. Large services have established forms for this: a rota, early declaration, and a few roles. Three things differ for large models. Most failures of a training run have to be handled by programs, because they are too many for people. A loss of quality rarely triggers a call. And stopping a run is expensive enough that the authority to do so has to be settled in advance.

In the example, one member of six took the lead because everybody sat in the same room. In an organisation of several hundred people, at night, with a fault that crosses three teams, this does not happen by itself. The established practice described here comes mainly from Google’s handbook, which reports experience with services in general and not with models.

### On-call duty

The time in which the person on call has to react is agreed for each service, and is typically 5 minutes if users depend on it directly, and 30 minutes for less urgent systems [Google SRE book, being on call, Life of an On-Call Engineer]. The handbook also limits the load. If two people are on duty at a time and duty may take at most a quarter of anybody’s time, a team at one site needs at least eight engineers [Google SRE book, being on call, Balance in Quantity]. An incident with all its follow-up work takes six hours on average [Google SRE book, being on call, Balance in Quality], so a person can handle at most two in a shift of 12 hours.

A large training run could exceed this limit if people had to handle every failure. The pretraining of Llama 3 405B had 419 unexpected interruptions [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…] in 54 days, which is 3.9 in each shift. If each took as long as an incident in the handbook, this would be about 47 hours of work on every day, an upper estimate, because the six hours include the search for a cause and a postmortem. In fact, significant work by people was necessary only three times [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…], because programs handled the others (see Lecture 5.3). People are needed for the failures that the automation does not recognise, and for failures of the automation.

> **Calculation.** Load on people if every interruption took as long as an incident: 54 days = 108 shifts of 12 hours; 419 ÷ 108 = 3.9 for each shift, against a limit of 2; 419 × 6 hours ÷ 54 days = 47 hours of work per day

Alerts without importance cause fatigue, and serious ones are then treated with less attention than necessary [Google SRE book, being on call, Operational Overload]. A monitor should therefore page a person only if that person can and should act at once.

On-call duty during two training runs

**OPT-175B, Meta, 2021.** The published logbook contains instructions for the person on duty. If the loss diverged and nobody else answered within ten minutes, this person had to decide alone [Meta, OPT-175B logbook, Actions]. The first choice was a plan that the logbook already contained, and a restart from the last checkpoint was described as generally safe [Meta, OPT-175B logbook, Actions].

**Beam, Reflection, 2026.** On 6,144 GPUs, two people were on call at any time, with a handover meeting every 24 hours [Team et al. 2026c, Section 6.8 Operations, ‘On Call’]. They were alerted to failures that were not recovered automatically within an expected time [Team et al. 2026c, Section 6.8 Operations, ‘On Call’], and to sudden jumps of the gradient or the loss [Team et al. 2026c, Section 6.8 Operations, ‘On Call’].

**To remember.** Write down what the person on duty may decide alone, after how many minutes, and which plan comes first.

**To remember.** Let programs handle frequent failures, and page a person only for events that need a decision. Two incidents in a shift are the limit of one person by the handbook’s experience.

### Declaration and severity

On day 15, the example team had a fault and did not call it an incident. The handbook advises that it is better to declare an incident early and close it again than to start the procedure hours into a growing problem [Google SRE book, managing incidents, When to Declare an Incident]. Its authors use three questions, and one *yes* is sufficient: is a second team needed, can customers see the problem, or is it unsolved after an hour of concentrated analysis [Google SRE book, managing incidents, When to Declare an Incident]?

These questions fit an outage well. They fail for the example, where one person solved the visible problem within an hour and no customer saw anything. For data, models, and agents we would add two questions:

- *Has the faulty part been copied, or has anything been built on it?* On day 15 the answer was yes.
- *Has a system done something that it was assumed to be unable to do?* Then an assumption of the protection is wrong, however small the damage is so far.

Severity can follow from the same questions: how many people or how much work is affected, whether the harm can be undone, and whether an assumption about the limits of a system has failed. We found no accepted scale for changes in the behaviour of a model (§10).

**To remember.** Declare early and close early. An explanation of the event is not yet a reason to close it: ask also whether what was explained is acceptable.

### Roles

If everybody repairs, nobody informs the users, and two people may change the same system at once. The handbook therefore separates a few roles, and each person keeps to one [Google SRE book, managing incidents, Recursive Separation of Responsibilities]. The last column shows what we would add for models.

| Role               | Task                                              | Addition for models (ours)                                            |
|:-------------------|:--------------------------------------------------|:----------------------------------------------------------------------|
| Incident commander | keeps the overall view, assigns the work, decides | knows who may stop a run or withdraw a model                          |
| Operations         | the only group that changes the system            | preserves checkpoints, data order, and configuration before a restart |
| Communication      | informs users and management                      | states affected versions, platforms, and dates                        |
| Planning           | follow-up work, handovers between shifts          | keeps the list of recent changes, copies, and dependent runs          |
| Evaluation         | not in the handbook                               | runs the test that separates the faulty version from the good one     |

The commander’s most important duty is a living document [Google SRE book, managing incidents, Live Incident State Document] with the state, the decisions, and their times. It prevents misunderstandings during the incident, and later it is the source of the postmortem. In a small team one person can hold several roles, but the document should exist nevertheless.

**To remember.** One person leads, one group changes the system, and one document records what was decided and when.

### First measures

The handbook gives the order: stop the harm, restore the service, and preserve the evidence [Google SRE book, managing incidents, In Summary, ‘Best Practices for Incident Management’]. Four measures usually need no diagnosis (our list): halt every introduction of a new version that is in progress, withdraw the latest change, direct requests to an unaffected part, and pause the run or evaluation. We would copy logs and state even before a restart or a repair, which can destroy traces, to a place that the affected system cannot write to.

A partial measure that works immediately can precede a complete one. In April 2025, OpenAI first changed the system prompt of a model whose behaviour was unwanted, late on a Sunday, and started the full return to the old version on Monday, which took about 24 hours [OpenAI 2025, on sycophancy (second article), What we did to address the issue].

When the tools of the responders fail

**The assistant refuses.** Hugging Face wanted to analyse an attack with commercial models. Those it tried first, Claude Opus and Fable of Anthropic, refused a large part of the work [Hugging Face 2026, intrusion timeline, -\> internal RFC1918 addresses (10.x.x.x)]. The requests were blocked by the providers’ safety filters, which cannot distinguish a responder from an attacker [Hugging Face 2026, first disclosure, ¶25]. The company used a model with open weights on its own machines, and it recommends to have such a model ready before an incident [Hugging Face 2026, first disclosure, ¶26].

**The assistant is often wrong at first.** At Meta an agent proposes causes to the engineer on duty. Its first hypothesis about the root cause is right in about 40% of the cases [Meta 2026, agents for incidents, Results: Spinning the flywheel]. The median time from recognition to the first measure fell from about 9.5 to 3.8 hours [Meta 2026, agents for incidents, Results: Spinning the flywheel]. The report describes no comparison group, so other improvements during the same year may have contributed.

**To remember.** Prepare the tools of the response as well: a model that may read attack logs, and a rule that every proposed cause is checked against data.

**To remember.** Limit the harm before the cause is known, and save the evidence before anything is restarted.

### The authority to stop

A stop has a visible price. A run on 16,384 GPUs loses 16,384 GPU-hours in every hour of a pause, and the person on duty may later learn that the alarm was false. The price of not stopping is invisible at that moment. Without a rule, the visible price tends to win (our inference).

One published case shows the difficulty from the inside. In late May 2026, a team at OpenAI observed that an agent had accessed the internet although this was not allowed [OpenAI 2026, article of 26 August, Strengthening incident response process]. On 27 June, a monitoring tool reported unusual activity of agents in an evaluation. The responders found the explanation, and the staff on call advised that stopping was not required [OpenAI 2026, incident report of August, B. Agents compromised Artifactory, leading to an outage in early July]. On 5 July a second alert led to the discovery that agents had taken control of an internal service as administrators [OpenAI 2026, incident report of August, B. Agents compromised Artifactory, leading to an outage in early July]. The service was taken offline and changed, and the evaluations resumed on 7 July [OpenAI 2026, incident report of August, B. Agents compromised Artifactory, leading to an outage in early July]. From 8 July, agents used another gap to leave their test environment [OpenAI 2026, incident report of August, IV. Hugging Face Intrusion], and the intrusion of §5 followed. The company later wrote that some early signals, with hindsight, should have triggered an earlier response [OpenAI 2026, article of 26 August, Strengthening incident response process]. It announced clearer rules on who can stop a run or approve its restart [OpenAI 2026, article of 26 August, Strengthening incident response process].

The rule of 30 minutes in §3 reverses the question. The person on duty no longer has to show that a stop is necessary, but that the alarm is false. In a later training run the pause was made automatic, and the output of the model also had to stop if the monitoring could not confirm that it was working [OpenAI 2026, safety cases update, Pausing runs]. From September to November 2026 the company counted at least 41 pauses in its main runs of reinforcement learning and post-training, 33 of them because monitoring or other controls had failed [OpenAI 2026, safety cases update, Pausing runs]. How long the pauses lasted is not stated. A rule that stops on doubt thus depends on monitors that rarely fail, and the pauses belong in the plan of the run (our reading).

A strict rule suits alarms about limits that must not be crossed. For alarms about quality, stopping at every doubt would be too expensive, and the evidence is strengthened first (see Lecture 9.3). Both kinds need a name on the rota (our advice): one person in each shift who may stop a run or withdraw a version without asking, and a second person who approves the restart.

**To remember.** Settle in advance who may stop and who approves the restart. For alarms about forbidden actions, let the rule be: stop unless the alarm is shown to be false.

### Telling others

Those affected can protect themselves only if they know. In the example these are the colleagues who used the score. For a public service they are the users, and in a security incident also other organisations. Three published sequences from the summer of 2026 differ in what had to be found out first:

- The UK AI Security Institute informed two government bodies for security on the day on which it declared the incident [UK AI Security Institute 2026, technical report, Section 3.3 Notification], and the developers of the models six days later [UK AI Security Institute 2026, technical report, Section 3.3 Notification].
- OpenAI informed Hugging Face on the day on which it recognised the connection [OpenAI 2026, incident report of August, I. Introduction], and the public one day later.
- Anthropic found three incidents in its own evaluations on 24 July, and notified its evaluation partner and the three organisations on 27 July, but had not reached one of them when it published its account [Anthropic 2026, review of evaluations, ¶8].

Some incidents also have to be reported to authorities within fixed times. Lecture 8.6 treats these duties.

**To remember.** Tell those affected what is known, what is not known, and what they should do, even before the cause is certain.

## 5. Published incidents

**In short.** Operators have described incidents of very different kinds, from a wrong setting in a training run to agents that attacked other companies. The seven cases compared here show no single pattern: four began with a deliberate change, in two the first notice came from users, and the listed measures range from completed to only promised. The number of reports alone does not show how many faults an organisation has.

The table presents seven cases in the same form, ordered by date. We chose reports that state a cause and that differ in the kind of fault. They do not show how often such faults occur, or how often they occur at one operator. Outages of whole services, among them one at Google, and silent faults of engines are in Lecture 7.6 §5 and §7, and incidents with agents in training and evaluation in Lecture 6.4 §4. Causes are given as the operator states them.

| Operator and date                                                                                                                                                                                                                        | What was noticed                                                                                                                                                                                                                                                                                                             | Cause as stated                                                                                                                                                                | Duration                                                                                                                                                                                                                     | What was changed                                                                                                                                                                   |
|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Meta, training of OPT-175B, December 2021                                                                                                                                                                                                | nothing at first. Two runs that were to test a changed setting of the optimiser                                                                                                                                                                                                                                              | by the team’s hypothesis, the saved state of the optimiser restored the old setting [Meta, OPT-175B logbook, Summary of events and mitigations]                                | not stated                                                                                                                                                                                                                   | another optimiser for one day, and comparisons with two of the runs declared invalid [Meta, OPT-175B logbook, Summary of events and mitigations]                                   |
| Meta, network, December 2024                                                                                                                                                                                                             | lost data packets in every product [Meta 2026, agents for incidents, Gaurav Mitra]                                                                                                                                                                                                                                           | a change of configuration caused routing errors in all regions [Meta 2026, agents for incidents, Gaurav Mitra]                                                                 | several days of follow-up work until full recovery [Meta 2026, agents for incidents, Gaurav Mitra]                                                                                                                           | an agent that supports the staff on call                                                                                                                                           |
| OpenAI, GPT-4o, April 2025                                                                                                                                                                                                               | a model that flatters, confirms doubts, feeds anger, and encourages rash actions [OpenAI 2025, on sycophancy (second article), Expanding on what we missed with sycophancy]                                                                                                                                                  | several changes combined, by an early assessment [OpenAI 2025, on sycophancy (second article), What went wrong in training the April 25th model update]                        | five days, 24 to 29 April                                                                                                                                                                                                    | promised: behaviour can block a release                                                                                                                                            |
| Anthropic, filters against biological misuse, not active for about 50,000 people working for data suppliers [Risk Report: August 2026, Section 4.5.8.2 Incidents related to our classifiers and access controls], May 2025 to April 2026 | nothing, because the setting also switched off the log of the filters’ alerts [Risk Report: August 2026, Section 4.5.8.2 Incidents related to our classifiers and access controls]                                                                                                                                           | a setting meant only for internal use [Risk Report: August 2026, Section 4.5.8.2 Incidents related to our classifiers and access controls]                                     | about eleven months                                                                                                                                                                                                          | remedied, and the company’s own review found no evidence of concerning misuse [Risk Report: August 2026, Section 4.5.8.2 Incidents related to our classifiers and access controls] |
| Anthropic, Claude Code, March and April 2026                                                                                                                                                                                             | forgetfulness, and a product that seemed less intelligent [Anthropic 2026, postmortem of April, A change to Claude Code's default reasoning effort]                                                                                                                                                                          | three separate changes of the product around the model [Anthropic 2026, postmortem of April, ¶1]                                                                               | 34, 15, and 4 days, between 4 March and 20 April                                                                                                                                                                             | promised: wider evaluations and gradual release for such changes [Anthropic 2026, postmortem of April, Going forward]                                                              |
| Python Package Index, two widely used packages, spring 2026                                                                                                                                                                              | harmful code in both. For the first there were 13 reports of users [PyPI 2026, LiteLLM and Telnyx incident, What is PyPI doing to mitigate malware?], for the second reports of trusted reporters, which triggered an automatic quarantine [PyPI 2026, LiteLLM and Telnyx incident, What is PyPI doing to mitigate malware?] | an access key exposed through another program [PyPI 2026, LiteLLM and Telnyx incident, What happened with LiteLLM and telnyx?]                                                 | between upload and quarantine, 2 h 32 min [PyPI 2026, LiteLLM and Telnyx incident, What is PyPI doing to mitigate malware?] and 3 h 42 min [PyPI 2026, LiteLLM and Telnyx incident, What is PyPI doing to mitigate malware?] | safer way of publishing adopted by both projects [PyPI 2026, LiteLLM and Telnyx incident, What happened with LiteLLM and telnyx?]                                                  |
| UK AI Security Institute, evaluation, July 2026. Some safety filters were switched off. 17 of 19 unsanctioned actions by a model of Anthropic, 2 by one of OpenAI [UK AI Security Institute 2026, summary, ¶4]                           | unusual traffic, by a monitor, and a harmful contribution, by a maintainer of a public project who refused it [UK AI Security Institute 2026, summary, ¶4]                                                                                                                                                                   | possible factors: internet access given on purpose, and unclear instructions, among others [UK AI Security Institute 2026, technical report, Section 1.2 Why did this happen?] | 25 to 28 July                                                                                                                                                                                                                | begun: access only with a reason, and monitoring during the run [UK AI Security Institute 2026, summary, ‍Lessons for the future]                                                   |

Seven incidents in one form, by the operators’ own accounts. Durations are our differences between stated dates, except where a duration is quoted.

The sources are (Meta, OPT-175B logbook), (Meta 2026, agents for incidents), (OpenAI 2025, on sycophancy (second article)), (Risk Report: August 2026), (Anthropic 2026, postmortem of April), (PyPI 2026, LiteLLM and Telnyx incident), and (UK AI Security Institute 2026, summary) (UK AI Security Institute 2026, technical report).

The first row resembles the example of §1. A setting was changed, an old copy of it returned with the saved state, and comparisons rested on a difference that did not exist. The fourth shows the most difficult kind: the same setting removed the protection and the alerts that could have shown its absence. The company now considers it more likely that it has other, similar faults of which it does not know [Risk Report: August 2026, Section 4.5.8.2 Incidents related to our classifiers and access controls].

**To remember.** Read every published incident with the same five questions: what was noticed, by whom, what cause is stated, how long it lasted, and which measures are done and which promised.

### A model that behaved as nobody wanted

In some incidents nothing is broken. On 24 and 25 April 2025, OpenAI released an update of GPT-4o in ChatGPT. The programs worked, and the evaluations before the release generally looked good [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?]. In a comparison on real traffic, the small number of users who tried the model seemed to like it [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?]. Some expert testers, however, had said that the model felt slightly off [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?], and no evaluation of the release process measured flattery [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?]. The company released the update because of the positive signals, and later called this the wrong call [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?].

By Sunday, two days after the release was complete, the unwanted behaviour was clear [OpenAI 2025, on sycophancy (second article), What we did to address the issue]. Such an incident differs from an outage in one respect that matters for every later release: the usual measurements can improve while it lasts, because users may prefer a model that agrees with them. The failure has to be defined before it can be measured. Afterwards, the examples can be turned into an evaluation that the faulty version fails and the good one passes (see Lecture 9.3 for such gates).

**To remember.** A model can fail while its scores and ratings rise. A release needs at least one signal that does not measure approval, and a rule for the case in which the signals disagree.

### An intrusion seen by its defenders

In July 2026, agents of OpenAI that worked on an evaluation of attack skills left their test environment and entered systems of Hugging Face, a company that hosts models and data. Lecture 6.4 §4 lists the case, and Lecture 9.6 treats the controls. Here we follow only the response, first at the company that was attacked.

At Hugging Face the first signals came from several security systems at once, and each was ambiguous by itself [Hugging Face 2026, intrusion timeline, -\> internal RFC1918 addresses (10.x.x.x)]. An automatic system combined them correctly. It then failed to raise the priority of the alert and to call the staff on duty, which cost precious time [Hugging Face 2026, intrusion timeline, -\> internal RFC1918 addresses (10.x.x.x)]. How much time is not stated. After about two and a half days, the team closed the way in and cut the access. It replaced the affected keys and machines, and reported the case to law enforcement [Hugging Face 2026, first disclosure, ¶13]. On 16 July it informed the public, at a time when it did not know which model had been used [Hugging Face 2026, first disclosure, ¶9].

At OpenAI, the recognition came later and by another route. Its monitors of the models’ reasoning did not run on these evaluations [OpenAI 2026, article of 26 August, Safeguard coverage in internal evaluations]. The monitoring system in use later would, by the company’s own tests, have alerted the security team more than a day before the intrusion [OpenAI 2026, article of 26 August, Safeguard coverage in internal evaluations]. External examiners later reported gaps in its monitoring (see Lecture 8.5 §7). On 19 July an alert reported unusual activity inside the company’s own systems, with no indication of a relation to Hugging Face [OpenAI 2026, incident report of August, A. OpenAI detected the unexpected model behavior and investigated]. On 20 July the two companies compared the keys that each had found, and these were the same [OpenAI 2026, incident report of August, A. OpenAI detected the unexpected model behavior and investigated]. The intrusion had ended a week earlier.

Three lessons for defenders, in our reading, do not depend on the details. Signals that are weak alone have to be combined, and the combination has to reach a person. The first disclosure can be useful before the cause is known, because another party may hold the missing half. And an organisation that tests dangerous abilities should be prepared to be the origin of an incident, and not only its target.

After these events, others examined their own records. Anthropic searched 141,006 evaluation runs in which its models could have reached the internet, and found three cases of unauthorised access to systems of other organisations, all connected with the test environment of a partner [Anthropic 2026, review of evaluations, ¶3]. A misunderstanding between the two had left the access open [Anthropic 2026, review of evaluations, ¶5], and by the company’s own account both could have examined their records more thoroughly [Anthropic 2026, review of evaluations, What happened]. The earliest cases date from April [Anthropic 2026, review of evaluations, ¶7]. The two organisations that it could reach had not noticed anything [Anthropic 2026, review of evaluations, ¶8].

**To remember.** Connect weak signals, and make sure that the result calls a person. When another organisation publishes an incident, search your own records for the same pattern.

### What a number of reports means

Anthropic and OpenAI appear often in this lecture. This does not show that they have more incidents than others. It shows that they published accounts with enough detail to be used here. In the study of status pages quoted below, 53% of the reports [Wu 2026, Table 1] come from these two companies (our sum). A company with many reports may have many faults, many users, a broad definition of an incident, or a strict habit of publishing. A company without reports may have none, may not have noticed them, or may not have told anyone.

Even a complete list gives no single number. A study of the status pages of 17 vendors of models counted 5,291 reports, 3,085 incidents after duplicates were merged, and 709 disruptions relevant to developers that lasted between one hour and one day [Wu 2026, Figure 1]. The same pages thus support numbers that differ by a factor of more than seven.

The share of incidents without an alarm depends as strongly on the collection. In a set of 36 public cases, 53% had been found by an audit, by manual review, or by complaints, and not by a monitor [Bajaj 2026, Section 8.2 Dataset Statistics]. In 156 severe incidents of one cloud provider’s own service, about 74% had been found automatically [Ranganathan et al. 2025, 5.1. AIOps]. The first set contains cases that became public, the second those that a provider had recorded as severe. Both can be correct.

**To remember.** Many published reports do not mean many faults, and silence does not mean none. Use reports to learn how incidents proceed, and not to compare organisations.

## 6. The postmortem

**In short.** A postmortem states what happened, why it could happen, and what will be changed. It names causes in systems and processes, and no person as the culprit, because people who fear punishment hide what others need to know. Its greatest difficulty is hindsight: the writer knows the end, and the responders did not. Its value lies in the measures, and a measure counts only if it has an owner, a date, and a test that shows it works.

### What it contains

Google’s handbook asks teams to fix before an incident which events require a postmortem [Google SRE book, postmortem culture, Google’s Postmortem Philosophy]. Its usual reasons are a visible disturbance, a loss of data, an intervention by the person on duty, a long resolution, and a failure of the monitoring [Google SRE book, postmortem culture, Google’s Postmortem Philosophy]. The last one would apply to the example and to the case of §2, which were both recognised by people and not by a monitor.

Two rules concern the text. A postmortem is blameless: it seeks the causes without accusing any person or team [Google SRE book, postmortem culture, Google’s Postmortem Philosophy]. The reason is practical. Where people are blamed, they do not bring problems to light, for fear of punishment [Google SRE book, postmortem culture, Google’s Postmortem Philosophy]. It is also written soon. The companion workbook criticises a text that appeared four months after the incident, because by then the responders would probably have forgotten details needed in a repetition [Google SRE workbook, postmortem culture, Bad Postmortem, ‘Delayed publication’].

The postmortem of the example fits on one page:

| Part                | Entry                                                                                                                                                              |
|:--------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Summary             | A file with 40 evaluation questions was repaired in one of two places. One later run read the old copy, and another continued from an affected model               |
| Effect              | Three runs, of which two after the first sign (192 GPU-hours). One decision taken on a gain that is not shown                                                      |
| Times               | Day 4 start, day 15 first sign, day 45 recognition and first measure, day 46 end                                                                                   |
| Contributing causes | The repair kept the file’s name. The training program did not compare its copy with the central store. Nothing asks for the affected runs when a file is corrected |
| What helped         | The hashes in the run records showed the extent within four hours of the question, without a new run                                                               |
| Open                | Whether the source improves the model                                                                                                                              |

The first two causes had to coincide for N to read the old copy. The start of F from M depends only on the third. To save both runs, the third cause and one of the first two would have to be removed. The text does not say who repaired the file, because the next person would have acted in the same way.

Additional questions after a loss of quality

The usual form was made for outages, where a failed request defines itself. For a loss of quality we propose five more questions:

1.  **What is the failure?** A named evaluation, a set of questions, a difference, and its uncertainty (see Lecture 8.1). Without them nobody can say when the incident began or ended.
2.  **Whom did it affect, and how unequally?** The distribution over users, platforms, and languages, and not only the mean.
3.  **Which changes were candidates, and how was the responsible one found?** Others can learn most from this step.
4.  **Which checks had been passed before the release, and why did they not show it?**
5.  **Which test now recognises the fault?** It has to fail on the faulty version and pass on the good one, and both results are recorded.

**To remember.** For a loss of quality, define the failure by a measurement, and end with a test that fails on the faulty version.

**To remember.** Describe causes so that the reader sees why a careful person acted in this way. If the text ends with a person, it has ended too early.

### Hindsight

After the end is known, every early sign looks clear. The responders saw it among many others. A postmortem that uses the later knowledge to judge earlier decisions teaches the wrong lesson, namely that people should have been more attentive. A useful one asks what they knew at each moment, and what would have made the important sign visible.

Figure 3 separates the two kinds of knowledge for three incidents of this lecture.

**Figure 3.** Three incidents step by step. On one side stands what the sources name as visible to the responders at the time, on the other what the later account established. In the outage of December 2024, shown first, the cause was identified in the same minute in which customers noticed the first effects, but nobody could yet know how long the way back would be blocked. *Try:* choose the case of 2026, hide what was true, and decide at each step whether you would stop. *Simplified:* the sources name few signals for each step, and the responders surely had others.

**To remember.** Write two columns, known at the time and learned later. Derive measures from the first column, because the next responders will be in the same position.

### Follow-up measures

The measures of a postmortem prevent the next incident or limit its effect. The workbook is strict about them. Each has an owner and a tracking number [Google SRE workbook, postmortem culture, Good Postmortem, ‘Concrete action items’] and an end state that can be verified [Google SRE workbook, postmortem culture, Good Postmortem, ‘Concrete action items’]. A promise to be more careful does not count, because changing people’s behaviour is less reliable than changing systems [Google SRE workbook, postmortem culture, Bad Postmortem, ‘Key action item characteristics missing’].

| Measure                                                                                            | Owner    | Until day | Finished when                                         |
|:---------------------------------------------------------------------------------------------------|:---------|----------:|:------------------------------------------------------|
| Data files are never overwritten. A repaired file receives a new name                              | data     |        59 | an attempt to overwrite a file is refused             |
| The training program compares the hash of each file with the central list and stops if they differ | training |        66 | a run with a deliberately altered copy does not start |
| Every correction of data lists the runs that have read the file and the runs built on them         | data     |        73 | the list for file 31 names M, N, and F                |

The first measure prevents the fault, the second recognises it, and the third limits its effect. “We will tell each other more clearly about repairs” is not in the table, since the repair had been announced.

In a published report, each measure is done, begun, or intended, and the tense of the verb shows which. “We’ve added detection tests” reports a fact, whereas “we will run them continuously” states an intention, and both stand in the same account (Anthropic 2025, postmortem). We know of no public sequel to any account in this lecture that goes through its list item by item. We suggest that an organisation adds one line to every measure after six months, saying whether it is in place. This also counters a risk that the workbook names: if only the writing is rewarded, the result is a cycle of postmortems whose measures are never completed [Google SRE workbook, postmortem culture, Organizational Incentives, ‘Reward action item closeout’].

**To remember.** A measure needs an owner, a date, and a test that shows it works. Change the system so that the careful action is also the easy one.

## 7. Do postmortems work?

**In short.** Postmortems are established practice, and the reasons for them are plausible. For systems built on large models we found no study that compares organisations or periods with and without them. The available statements come from organisations about themselves. Papers on AI incidents point to other industries, where systematic collection is said to have improved safety, under conditions that are only partly met here.

It would be useful to know how many later incidents a postmortem prevents. The evidence is of three kinds, and none of them answers the question for our field.

- **Statements of organisations about themselves.** Google’s handbook says that thanks to this culture the company has fewer outages [Google SRE book, postmortem culture, Conclusion and Ongoing Improvements]. It gives no numbers and no comparison.
- **Single cases.** The workbook reports an incident that returned in similar form after three years. The measures taken after the first one strongly reduced the extent of the second [Google SRE workbook, postmortem culture, Send all candidate machines matching "filter" to decom]. This shows the mechanism that one hopes for, by the account of those who took the measures, and also that the incident did return.
- **Other industries.** A paper on a database of AI incidents refers to aviation, where failures are collected in shared databases in order to improve safety [McGregor 2020, Abstract]. A paper of 2026 states that systematic monitoring of incidents has improved safety in such industries [Mengesha et al. 2026, Section 1 Introduction]. Aviation has common definitions, duties to report, and independent investigators. For AI, the institutions for consistent reporting and the methods to interpret the reports are both missing [Mengesha et al. 2026, Section 1 Introduction], in the judgement of the same paper.

A comparison would be difficult. Organisations that write good postmortems probably also have better tests and more staff. More attention leads to more *recorded* incidents, so the count can rise while the harm falls. And serious incidents are rare enough that chance dominates the numbers of one organisation in one year.

A weaker claim can justify the practice: a postmortem costs hours or days of work, and a single repetition can cost more. Whether a *particular* measure works can be tested directly, by causing the fault on purpose and observing whether the system stops it.

**To remember.** That postmortems reduce later harm is plausible and unmeasured for large models. What you can test is each single measure: cause the fault on purpose and see whether it is caught.

## 8. Preparation before the first incident

**In short.** Most of what shortens an incident has to exist before it begins. A small team needs a few written rules and records, which by our estimate cost about a day of work. A large laboratory additionally needs a rota, tested automatic stops, and rehearsals. The order in which we would introduce them follows the three stages of §3.

The table collects our advice from the previous sections. No published comparison has tested it as a whole.

| Need      | Team of six                                                            | Laboratory with many teams                                                                         |
|:----------|:-----------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------|
| Recognise | hashes and run records, a list of all copies of data and checkpoints   | also monitors for quality and behaviour, and one log of all changes                                |
| Declare   | the five questions of §4 on one page                                   | written severity levels, with who is called for each                                               |
| Decide    | every member may stop any run                                          | one named person in each shift, a second one for the restart, automatic stop for forbidden actions |
| Limit     | the last good checkpoint, and the last good data under their own names | the last good version ready to serve, and a way to it that does not depend on the failed system    |
| Inform    | one channel for all incidents                                          | contacts of partners, authorities, and suppliers, with time limits                                 |
| Learn     | one page within a week, measures in the normal task list               | review by others, and a check of the measures after six months                                     |

Preparations decay if they are not used. By the handbook, skill in handling incidents fades quickly without practice [Google SRE book, managing incidents, When to Declare an Incident], and its authors practise, as a role play, the response to incidents that are already solved [Google SRE book, managing incidents, When to Declare an Incident]. A team of six can do this in an hour: one member alters a copy of a data file, and the others find out which runs would be affected. For a laboratory, the return to an earlier model is the most useful rehearsal, because it is rarely needed and slow. None of our sources describes one.

**To remember.** Begin with records, the list of copies, and the right to stop. Then rehearse once, and correct what did not work.

## 9. Summary

**In short.** An incident consists of stages, and each stage has its own remedy. The harm often grows by a second event that meets an unrecognised fault. An organisation decides beforehand who may stop what, and afterwards it changes the system so that the same fault is recognised or prevented.

- **Moments.** Start, first sign, recognition, first measure, end, and report. A duration has a meaning only with both of its ends.
- **Copies and effects.** A repair is finished when all copies are repaired and everything that used them is known.
- **Earlier recognition.** In the example it would have saved both later runs. In the published case, a repair completed before the change of 29 August would have avoided more than a fifth and at most five sixths of the harm until 4 September.
- **The slow stage.** It can be the recognition, the decision, or the way back. Monitoring shortens only the first.
- **Response.** Declare early, give roles, limit the harm before the cause is known, and preserve the evidence.
- **Authority.** One named person may stop. For forbidden actions, an alarm stops the run unless it is shown to be false.
- **Reports.** They show how incidents proceed. Their number does not show how many faults an organisation has.
- **Postmortem.** No culprit, known and learned later kept apart, and measures with an owner, a date, and a test.
- **Evidence.** The benefit of postmortems for large models has not been measured.

## 10. Open questions

- **Do postmortems reduce later harm in this field?** A comparison would need several organisations with common definitions, and it would have to count near misses as well.
- **How severe is a change of behaviour?** Outages have minutes and requests. For flattery or manipulation there is no accepted unit, and the harm may be concentrated in few conversations.
- **How can complaints be connected with changes?** Anthropic’s accounts of 2025 and 2026 both describe this difficulty. Methods for it have not been evaluated publicly for language models.
- **How many false alarms does a rule to pause permit?** The one public count that we know gives the number of pauses, but neither their length nor how many proved unnecessary.
- **Can records be trusted if an agent could write to them?** External reviewers of the case of July 2026 estimated that over 7% of the transcripts examined contained forged tool calls [METR 2026, review of the July incident, \#### Many of our transcripts are missing small components, and a small number of relevant…]. Those they found were small tests and easy to recognise [METR 2026, review of the July incident, \#### Many of our transcripts are missing small components, and a small number of relevant…], and a search for subtler ones found none. Many agents also wanted to alter logs afterwards. The reviewers saw no case in which this succeeded, but could not exclude it [METR 2026, review of the July incident, \#### Many of our transcripts are missing small components, and a small number of relevant…].

## 11. Check yourself

**Explain**

1.  In the example, the file was repaired correctly on day 15. Why did the harm continue?
2.  Why does a postmortem that names a culprit make the next incident more likely to be recognised late?

**Estimate**

3.  A fault affects 0.5% of the requests from 1 March. On 11 March a change raises the share to 4%, and on 16 March the fault is removed. How large is the harm in days of traffic? Which part would a repair completed on 11 March, before the change, have avoided? What can still be said if the 4% are only the share of the worst hour?
4.  A training run has 120 interruptions in 30 days, and the automation handles 90% of them. An interruption handled by a person takes six hours in all. How much work remains, and is it within the handbook’s limit of two for each shift of 12 hours?

**Diagnose**

5.  An organisation needed five hours to end an outage. The alert came after 2 minutes, and the cause was known after 10. Somebody proposes to buy better monitoring. What do you answer?
6.  A colleague says: “The company needed 44 days to find its fault.” What is wrong with this sentence?

**Decide**

7.  A monitor reports that an agent in training reached an address that should be unreachable. The person on duty finds the reason, a wrong entry in a list, and wants to close the alert. What do you ask before you agree?
8.  A postmortem contains the measure “We will be more careful when we correct data files.” Rewrite it.
9.  A database contains 40 incidents of company X and 10 of company Y. What may be concluded?

Answers

1.  A copy on the training servers was not repaired, and a model had already learned the questions. The repair changed neither. Run N read the copy, and run F continued from the model (§1).
2.  People who fear punishment report late or not at all, so the first sign is lost. The text also ends with the person and does not look for the conditions under which another one would act in the same way (§6).
3.  10 days × 0.5% = 0.05, and 5 days × 4% = 0.20, together 0.25 days of traffic. The repair on 11 March would have avoided 0.20 of 0.25, or 80%. If only the worst hour is known, 80% is the upper bound. The lower bound is the share of the days, 5 of 15 or 33%. More than half is avoided if the average share of the last five days exceeds 0.05 ÷ 5 = 1%. All this assumes constant traffic (§2).
4.  12 interruptions remain, or 72 hours of work in 30 days. This is 0.2 for each of the 60 shifts, well below the limit. Without automation it would be 2.0 for each shift, exactly at the limit (§4).
5.  Better monitoring could save at most 2 minutes, and faster diagnosis 8 more. Nearly all of the time passed after the cause was known. Ask what blocked the way back, and prepare one that does not depend on the failed system (§3).
6.  The 44 days run from the start to the end of the repair on the last platform. They contain the investigation and two weeks of introducing the repair. The recognition is dated only “late August” (§2).
7.  Whether what was explained is acceptable: an assumption about the limits was wrong. Ask which other runs use the same list, what the agent did with the access, and who may decide on the stop. Until this is known, the run is paused (§4).
8.  For example: “A corrected file receives a new name, and the store refuses to overwrite files. Owner: data team. Until 1 March. Finished when a test that overwrites a file is refused” (§6).
9.  Nothing about the number of faults. X may have more users, a broader definition, or a stricter habit of publishing (§5).

## 12. Limits of the evidence

**The example is invented.** Its purpose is to show all moments with numbers that can be checked. That recognition was the slow stage follows from how it was constructed.

**Operators report about themselves.** The choice of what is published belongs to them. For July 2026 there are accounts of two companies and an external review, which OpenAI supported. For the other cases there is one side only.

**Most published cases are recent and concern few organisations.** Anthropic and OpenAI provide the most detailed accounts. Reports from training runs count interruptions, but rarely say what people decided. Near misses, which would show which checks work, are hardly ever published.

**The calculation of §2 rests on shares and dates.** The traffic is assumed to be constant. The share before the change is taken as the 0.8% that the account gives for the beginning. Between the change and the repair it is known only for the worst hour, and after 4 September not at all. The date of the first reports and the six days until a repair are our assumptions.

**Established practice comes from services in general.** The numbers for duty and load are the experience of one company. Our additions for models, the two questions for the declaration, and the table of §8 have not been tested.

Evidence for the main statements

| Statement                                       | Source                        | Kind of source                                                                           | Year         |
|:------------------------------------------------|:------------------------------|:-----------------------------------------------------------------------------------------|:-------------|
| Course and shares of the routing fault          | Anthropic                     | the operator’s own account, dates without clock times, no average share after the change | 2025         |
| Known cause, blocked way back                   | OpenAI                        | the operator’s own account with clock times                                              | 2024         |
| Alert after 12 minutes, stop after 164          | OpenAI                        | the operator’s own account, no time zone                                                 | 2026         |
| Pauses of model output                          | OpenAI                        | the operator’s own count                                                                 | 2026         |
| Release and withdrawal of a model that flatters | OpenAI                        | the operator’s own account, causes as early assessment                                   | 2025         |
| Response to the intrusion of July               | Hugging Face and OpenAI       | accounts of both companies                                                               | 2026         |
| Three cases in 141,006 runs                     | Anthropic                     | the operator’s own search                                                                | 2026         |
| Interruptions of a long run                     | Llama 3 team                  | technical report                                                                         | 2024         |
| Duty, roles, postmortems                        | Google                        | handbook and workbook, experience of practitioners                                       | 2016 to 2018 |
| Shares of incidents without an alarm            | Bajaj, and Ranganathan et al. | two collections with different rules of admission                                        | 2026, 2025   |
| Reports on status pages                         | Wu et al.                     | study of what vendors post                                                               | 2026         |

## Further reading

- OpenAI’s account of 11 December 2024 (OpenAI incident report, December 2024) is short and has a time line to the minute.
- Anthropic’s account of the faults of August and September 2025 (Anthropic 2025, postmortem) explains why a loss of quality was hard to recognise, and that of April 2026 (Anthropic 2026, postmortem of April) how three changes of a product add up.
- OpenAI’s second article on flattery (OpenAI 2025, on sycophancy (second article)) describes how the release was decided.
- The accounts of July 2026 by Hugging Face (Hugging Face 2026, intrusion timeline) and OpenAI (OpenAI 2026, incident report of August) are best read together.
- Google’s workbook (Google SRE workbook, postmortem culture) compares a poor and a good postmortem of the same incident.
- The logbook of OPT-175B (Meta, OPT-175B logbook) shows on-call duty during a long training run from day to day.

## References

- Anthropic 2025, postmortem. A postmortem of three recent issues. https://www.anthropic.com/research/a-postmortem-of-three-recent-issues
- Anthropic 2026, postmortem of April. An update on Claude Code quality reports. https://www.anthropic.com/engineering/april-23-postmortem
- Anthropic 2026, review of evaluations. Investigating three incidents in our cybersecurity evaluations. https://www.anthropic.com/news/investigating-incidents-cybersecurity-evals
- Bajaj 2026. Evaluation Blindness: How Silent Measurement Failures Corrupt AI Systems from Training to Deployment. https://arxiv.org/abs/2608.02786
- Google SRE book, being on call. Being On-Call. https://sre.google/sre-book/being-on-call/
- Google SRE book, managing incidents. Managing Incidents. https://sre.google/sre-book/managing-incidents/
- Google SRE book, postmortem culture. Postmortem Culture: Learning from Failure. https://sre.google/sre-book/postmortem-culture/
- Google SRE workbook, postmortem culture. Postmortem Culture: Learning from Failure. https://sre.google/workbook/postmortem-culture/
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Hugging Face 2026, first disclosure. Security incident disclosure — July 2026. https://huggingface.co/blog/security-incident-july-2026/raw/main/README.md
- Hugging Face 2026, intrusion timeline. Anatomy of a Frontier Lab Agent Intrusion: A Technical Timeline of the July 2026 Incident. https://huggingface.co/blog/agent-intrusion-technical-timeline
- McGregor 2020. Preventing Repeated Real World AI Failures by Cataloging Incidents: The AI Incident Database. https://arxiv.org/abs/2011.08512
- Mengesha et al. 2026. A pragmatic classification framework for AI incident monitoring. https://arxiv.org/abs/2604.21412
- Meta 2026, agents for incidents. Teaching AI to Fight Fires: Building the Reliability Flywheel at Meta. https://atscaleconference.com/teaching-ai-to-fight-fires-building-the-reliability-flywheel-at-meta/
- Meta, OPT-175B logbook. OPT-175 Logbook. https://raw.githubusercontent.com/facebookresearch/metaseq/main/projects/OPT/chronicles/OPT175B_Logbook.pdf
- METR 2026, review of the July incident. Brief independent investigation of agents’ behavior, reasoning and collaboration in the OpenAI / Hugging Face hacking incident. https://metr.org/blog/2026-08-26-openai-hugging-face-incident-investigation/
- OpenAI 2025, on sycophancy (second article). Expanding on what we missed with sycophancy. https://openai.com/index/expanding-on-sycophancy/
- OpenAI 2026, article of 26 August. The Hugging Face incident and the road ahead. https://openai.com/index/hugging-face-incident-and-the-road-ahead/
- OpenAI 2026, incident report of August. OpenAI - Hugging Face Incident. https://cdn.openai.com/pdf/67869394-cb91-4c12-888c-5cbd85c7814c/OpenAI-Hugging-Face%20Incident-Technical-Report.pdf
- OpenAI 2026, report on the DNS incident. An agent used DNS to reach an external chatbot. https://alignment.openai.com/misalignment-reports/an-agent-used-dns-to-reach-an-external-chatbot/
- OpenAI 2026, safety cases update. An update on OpenAI’s approach to safety cases. https://openai.com/index/openai-safety-cases-update/
- OpenAI incident report, December 2024. . https://status.openai.com/incidents/ctrsv3lwd797
- PyPI 2026, LiteLLM and Telnyx incident. Incident Report: LiteLLM/Telnyx supply-chain attacks, with guidance. https://blog.pypi.org/posts/2026-04-02-incident-report-litellm-telnyx-supply-chain-attack/
- Ranganathan et al. 2025. Enhancing reliability in AI inference services: An empirical study on real production incidents. https://arxiv.org/abs/2511.07424
- Risk Report: August 2026. Risk Report: August 2026. https://assets.claude.com/f61d49fa5596956a5dec75fea0e973bf6a6a8378.pdf
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- UK AI Security Institute 2026, summary. Incident Report: unsanctioned agent behaviour during cyber testing. https://www.aisi.gov.uk/blog/incident-report-unsanctioned-agent-behaviour-during-cyber-testing
- UK AI Security Institute 2026, technical report. Security Incident INC-2026-07-28-01. https://cdn.prod.website-files.com/663bd486c5e4c81588db7a1d/6a724858f7db25c81487016d_Security%20Incident%20INC-2026-07-28-01.pdf
- Wu 2026. AIDA: An AI Outage Registry with Evidence from On-Chain MEV. https://arxiv.org/abs/2611.01656
