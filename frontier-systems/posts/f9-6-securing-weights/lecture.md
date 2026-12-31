# Security of weights and the pipeline

Source: https://xserban.github.io/folia/frontier-systems/posts/f9-6-securing-weights/ · Version 0.11 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [DeepSeek 2025, inference system overview, ¶15], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a laboratory protects the weights of a model and the programs and data around them. This lecture builds on 9.1 (hashes and records), on 6.4 (isolation of an agent’s program), and on 7.6 (operation of a fleet). Lecture 8.5 treats attacks on a model through its inputs, and 9.5 the response to incidents.*

## Introduction

The product of a training run is a file. It contains the weights of the model, and whoever has a copy can run the model, change it, and remove its safeguards. A run that occupied thousands of accelerators for months can thus be taken in the time needed to copy a file, and a copy cannot be called back. Lecture 9.4 describes how a model leaves a laboratory on purpose. This lecture asks how to prevent it, or a part of the work behind it, from leaving in any other way.

The question concerns more than the file. Weights are read by training jobs, evaluations, and serving machines, and these run programs that were partly written elsewhere, on data that partly come from outside. An attacker who alters one of these programs or data sets does not need to steal anything in order to do harm. *Securing the pipeline* therefore means two things: nothing valuable leaves unnoticed, and nothing enters or changes unnoticed.

Scale affects the problem in three ways. The weights become more valuable, so that more capable attackers take an interest in them. They exist in more places, because every server that trains or serves the model holds them or a part of them. And they become larger. The last effect can help the defender, since a large file takes time to move through a narrow connection. How much time, and what this delay is worth, is the first calculation of the lecture.

**Running example.** A laboratory has a model with one trillion weights, stored in one byte each: a file of 1 TB. It serves the model on 200 servers. Each has 8 GPUs, whose memory together holds the whole file. The answers of all servers amount to 100 billion tokens per day. The weights are secret, and the answers go to users on the internet. The laboratory and all its numbers are invented. The size is realistic: a published fleet for two models had, on one day in February 2025, on average 226.75 servers [DeepSeek 2025, inference system overview, ¶15] and produced 168 billion tokens in a day [DeepSeek 2025, inference system overview, ¶17].

**Perspective and sources.** The lecture takes the side of the defender throughout. For each control it asks what it refuses, what it only makes harder, what it leaves open, and how its failure would be noticed. From real cases it takes the kind of weakness, the missing control, and the remedy, and not the course of the attack. Three kinds of evidence occur and should be kept apart: the judgement of experts, which has produced most lists of controls, measurements, which exist for a few controls and mostly for small models, and reports of organisations about themselves.

**Outline.** The background explains threats, keys, and signatures. §1 calculates the time of a theft with and without a limit on the outgoing traffic (Figure 1). §2 compares attackers with controls. §3 treats access, copies, and keys, and §4 the question whether weights could leave inside the answers. §5 follows a program from its source code to a running job (Figure 2). §6 treats people and software agents with valid access. §7 compares what six companies have promised and reported. §8 describes how a theft is noticed and what can be restored.

**To remember.** The weights hold the value of the whole run in one file. Their size gives the defender time, as long as the legitimate traffic is small in comparison. Estimate both before you rely on the delay.

## Background: attackers, keys, and signatures

**In short.** Every statement about security refers to a particular attacker and a particular way in. A control makes some ways harder, and no control closes all of them. Encryption protects a file that is stored or sent, but a program that computes with the weights needs them in readable form. A hash shows that a file has changed, and a signature shows in addition with which key it was signed.

### Threats and controls

A threat model states what is protected, against whom, and along which ways an attack could come. Without it, the sentence “the weights are secure” has no meaning. Three properties can be attacked. *Confidentiality* means that only authorised people and programs can read something, *integrity* that nobody has changed it without permission, and *availability* that it can be used when it is needed. The theft of weights violates confidentiality, and an altered program or data set violates integrity.

A security control is a measure against some of these ways: a technical mechanism, a procedure, or a rule. The unauthorised transfer of data to the outside is called exfiltration, and data that leave a protected environment for any reason are its *outgoing traffic* (in the literature: egress). An *insider* is somebody who already has valid access.

Because each control can fail, several are used behind one another, so that the failure of one does not open the system [Frontier Model Forum, foundational security brief, ¶8]. This is called *defence in depth*. It works only if the layers do not fail for the same reason.

### Encryption and keys

*Encryption* transforms a file so that it can be read only with a *key*, a secret number of a few dozen bytes. Data can be protected in this way while they are stored and while they are sent. While a program computes with them, they normally have to be readable in the memory of the machine. The difficult part of protecting weights therefore begins where the encrypted file ends, on the machines that use it.

### Hashes and signatures

A hash is a fingerprint of a file (see Lecture 9.1 §2). Two files with different contents have different hashes for all practical purposes, so a hash that was noted earlier reveals any change. It does not help if an attacker can replace the file and the noted hash together.

A digital signature closes this gap. The owner computes it from the hash with a *private key*, which is kept secret. Everybody else can check it with the matching *public key*, which can be distributed while the private one stays secret [NIST SP 800-53 Rev. 5, Implement cryptographic mechanisms to protect the integrity of audit information and audi…]. An attacker who alters the file cannot produce a valid signature without the private key. The signature thus proves two facts: the file has not changed since it was signed, and it was signed with this key. Whether the rightful holder used the key, and whether the content is harmless, are different questions.

**To remember.** Ask of every control: against which attacker, and what happens when it fails? Encryption moves the problem to a key, and a signature moves the question from the file to the key and to everybody who could use it.

## 1. One theft and a limit on traffic

**In short.** Without a limit, 1 TB can leave over one fast network link in 80 seconds. The answers of the whole service need less than a thousandth of that link. A limit just above the need of the service therefore extends the theft to about a day. A daily total with an alarm extends it to ten days, unless the alarm is triggered before. Such a delay is useful only if somebody notices the theft in the meantime. It does not protect small files, and it does not stop a person who carries out a disk or uses a permitted way. Compression of the weights shortens every period.

We assume the worst case for the calculation: an attacker controls the serving machines, on which the weights lie readable in memory. Whatever these machines may send to the outside, the attacker may send as well. What remains to the defender is the connection to the outside.

### The traffic of the service

A limit must not disturb the service, so the first step is to calculate what the service needs.

The 200 servers produce 100 billion tokens per day. We count four bytes of text for each token, an assumption that is reasonable for English. The answers of a whole day are then 400 GB, on average 37 Mbit/s for the entire cluster. A single server can be connected with 100 Gbit/s. The whole service thus needs less than a thousandth of what one of its 200 servers could send. At the full rate of one such link, the weights would be gone in 80 seconds.

> **Calculation.** Text that leaves the serving cluster: 100 billion tokens × 4 bytes = 400 GB per day; 400 GB ÷ 86,400 seconds = 4.6 MB per second; × 8 bits = 37 Mbit/s, or 0.19 Mbit/s for each server

> **Calculation.** One copy over one network link: 1 TB = 8,000 Gbit; 8,000 Gbit ÷ 100 Gbit/s = 80 seconds

Weights are large and answers are small, and this contrast is the basis of everything that follows. It depends on one decision about the design. Answers are usually sent word by word, and the technical information around every word can exceed the word itself. If a token with its packaging takes 200 bytes, the same answers amount to 20 TB per day, and a limit that admits them also admits a copy of the weights in 1.2 hours. The connections of the users should therefore end at a *gateway*, a separate machine outside the protected environment that holds no weights. The serving machines send it only the bare text. A proposal of 2024 [Greenblatt 2024, We can probably heavily compress (text) model outputs] describes such a separation, with answers that are compressed in addition.

> **Calculation.** The same answers with their packaging: 100 billion tokens × 200 bytes = 20 TB per day = 1.9 Gbit/s; 1 TB ÷ 20 TB per day = 1.2 hours

**To remember.** First calculate what the service has to send. For a large language model it is a tiny part of what its machines could send, provided that only the text crosses the boundary.

### A limit on the rate and a daily total

An egress limit is a cap on the bytes that may leave a protected environment. It has to be enforced by a device that the serving machines cannot reach or reconfigure, and it applies to the sum of all servers. A limit for each server alone would not be sufficient, because the shares of 200 servers add up.

**The rate.** Traffic varies during the day. We assume that the busiest hour needs twice the average, 74 Mbit/s, and set the limit at 100 Mbit/s, which leaves a reserve of about a third. No user notices it. If the whole rate were misused, one copy would take 22 hours, a thousand times longer than without a limit. The answers would then no longer arrive, and the operator would notice the failure. The defender therefore plans with the more difficult case, in which the service continues. The limit then still admits 63 Mbit/s beside the answers, and a copy takes 35 hours.

> **Calculation.** One copy under a limit of 100 Mbit/s: 1 TB = 8,000,000 Mbit. ÷ 100 Mbit/s = 80,000 seconds = 22 hours; Beside the answers: 100 − 37 = 63 Mbit/s; 8,000,000 Mbit ÷ 63 Mbit/s = 127,000 seconds = 35 hours

**The daily total.** The limit on the rate is generous for most of the day, since it is made for the busiest hour. A second limit uses this. A normal day has 400 GB, and we assume that the busiest day has 440 GB. If more than 500 GB leave in 24 hours, an alarm calls the staff on duty, and the connection is slowed until they have found the reason. On a normal day, the total admits 100 GB beside the answers, and a copy that triggers no alarm takes ten days. On a quiet day it admits more, which is the reason for the third measure.

> **Calculation.** One copy under a daily total of 500 GB: The rate alone admits 100 Mbit/s × 86,400 seconds ÷ 8 = 1,080 GB per day; Beside the answers: 500 − 400 = 100 GB per day; 1,000 GB ÷ 100 GB = 10 days

**The unexplained remainder.** The gateway knows how many answers it has passed on. If the bytes that crossed the boundary are compared with the bytes of these answers every day, a difference of more than 1% can be investigated. At most 4 GB per day could then leave without an investigation, and a copy would take 250 days. The comparison presupposes that logs, measurements, and the technical information of the connection are counted separately. For an answer of 1,000 tokens, 1% is only 40 bytes, about as much as the headers of a single packet.

> **Calculation.** One copy in 1% of the traffic: 1% of 400 GB = 4 GB per day; 1,000 GB ÷ 4 GB = 250 days

The table and Figure 1 collect the results. The last column assumes that the weights were compressed to a seventh of their size. This factor was measured on one model of 1.5 billion parameters, and we hold no measurement for a model as large as the example.

| Arrangement                                       | Rate that remains open | One copy of 1 TB | Compressed 7-fold |
|:--------------------------------------------------|:-----------------------|-----------------:|------------------:|
| No limit, one link                                | 100 Gbit/s             |       80 seconds |        11 seconds |
| Limit on the rate, answers suppressed             | 100 Mbit/s             |         22 hours |           3 hours |
| Limit on the rate, answers continue               | 63 Mbit/s              |         35 hours |           5 hours |
| Daily total of 500 GB, answers continue, no alarm | 100 GB per day         |          10 days |          34 hours |
| Unexplained traffic below 1%                      | 4 GB per day           |         250 days |           36 days |

Time needed for one copy of the example’s weights. All values are our calculations for a normal day, and they hold only while the device that enforces the limit is not controlled by the attacker.

**Figure 1.** Time needed to move one copy of the example’s weights to the outside, on a logarithmic scale. The limits are taken from the normal service, which they do not disturb, and each further one lengthens the theft. *Try:* switch to the compressed copy. Every period becomes seven times shorter, and the daily total then gives little more than a day. The factor was measured on one model of 1.5 billion parameters only. *Simplified:* constant traffic on a normal day, the whole file is needed, and nobody intervenes.

The same order applies to other services (our advice). Each number is taken from normal operation and adjusted when it changes. If demand doubles and the limits stay, honest users are slowed. If the limits are raised far in advance, the protection shrinks.

A training environment is easier to protect. It serves no users, and what has to leave are mostly measurements and logs. If 5 GB per day are sufficient, one copy takes 200 days. A draft standard for the highest level of protection, by the non-profit group Security Level 5, requires for every environment with weights limits enforced in hardware [Thiergart et al. 2026, SL5 Supplemental Guidance], on the explicit condition that the models are much larger than the outputs that have to cross the boundary [Thiergart et al. 2026, SL5 Supplemental Guidance].

> **Calculation.** One copy out of a training environment: 1,000 GB ÷ 5 GB per day = 200 days; Compressed 7-fold: 29 days

**To remember.** Take the limit on the rate from the busiest hour, and the alarm from the daily total. Compare what left with what the service can explain.

### Time to notice

The value of a delay lies in the chance that somebody discovers the theft before it is complete.

Suppose that logs, alarms, and people together discover an active intrusion with a chance of 20% on each day. During 35 hours the chance is 28%, and during ten days 89%. The 20% are invented. No published value is known to us.

> **Calculation.** Chance that a theft is noticed before it ends: Assumed: 20% on each day, independently of the other days; 35 hours = 1.5 days: 1 − 0.8^1.5 = 28%; 10 days: 1 − 0.8^10 = 89%

An organisation that examines its alarms once a week gains little from a delay of 35 hours, whereas ten days would be sufficient for it.

**To remember.** Choose the delay from the time in which your organisation really notices and reacts, and not the other way round.

### What the limit does not stop

The calculation rests on several conditions, and each of them marks a gap.

| Gap                                                            | Why the limit fails                                          | What helps                                                  |
|:---------------------------------------------------------------|:-------------------------------------------------------------|:------------------------------------------------------------|
| A compressed copy                                              | the file is smaller than the plan assumes                    | more reserve in the plan, alarms that act within hours      |
| Small secrets, such as code, recipes, and keys                 | they are far smaller than any limit that is made for weights | few readers, records of access                              |
| A permitted way for large files, such as a release or a backup | it must be exempt from the limit                             | encryption, fixed receivers, approval by two people         |
| A person with access and a storage device                      | nothing passes through the network                           | no readable copies for people, control of devices and rooms |
| Weights hidden inside the answers                              | the traffic is explained                                     | checks of the answers (§4)                                  |
| An attacker who controls the limiting device                   | the limit is gone                                            | a separate administration, a second measurement             |
| Copying the behaviour by asking questions                      | the weights stay where they are                              | measures against such users (see Lecture 7.7 §5)            |

Two thousand pages of confidential documents are about 100 MB, or 0.02% of the daily total. No limit that is made for weights would notice them. The case is not invented: in January 2026, a court in the United States convicted a former engineer of Google who had copied more than two thousand pages [US Department of Justice, Ding verdict, ¶7] about the company’s infrastructure for AI to a private account (§6).

> **Calculation.** Two thousand pages under the same limits: 2,000 pages × 50 kB (assumed) = 100 MB; 100 MB ÷ 500 GB = 0.02% of the daily total

How far weights can be compressed

Inside a service, weights are often stored in 8 bits each (see Lecture 7.5). A stolen copy may be smaller, because it does not have to serve users quickly. A defender therefore needs to know how small it can become. A study has examined this question together with three defences, of which the authors consider one particularly attractive: marks in the weights that show the origin of a copy afterwards [Brown et al. 2026, Abstract]. Such marks do not prevent a theft. A model with 1.5 billion parameters needed only 1.15 bits per weight, and its accuracy in a knowledge test fell by 1.6 points [Brown et al. 2026, Section 4.2 Improved LLM Compression, ‘Results’]. Compared with 8 bits this is a factor of 7.

> **Calculation.** A compressed copy: 8 bits ÷ 1.15 bits = 7; 1,000 GB ÷ 7 = 143 GB; In 100 GB per day: 1.4 days, or 34 hours

Two observations limit the result. A model with 7 billion parameters lost much more, from 70.5% to 61.2% [Brown et al. 2026, Table 1], although it kept 2.26 bits. The two results cannot be compared directly, because the larger model received much less further training after the reconstruction [Brown et al. 2026, Section 4.2 Improved LLM Compression, ‘Setup’]. And the authors’ own estimate goes further than their measurement: they consider a compression of 16 to 100 times [Brown et al. 2026, Abstract] possible, counted from 16 bits per weight. For a large model they did not measure the accuracy (Brown et al. 2026).

**To remember.** Plan with a compressed copy. A factor of 7 is measured for one small model, and larger factors are estimates.

**To remember.** A limit protects large files on the network, and nothing else. Every permitted exception, every small secret, and every person with a disk needs a control of its own.

## 2. Attackers and controls

**In short.** Attackers differ in what they can spend and in where they begin. A widely used scale grades protection by the attacker that it can probably stop, from amateurs to the most capable states. Most ways into a laboratory have nothing to do with machine learning. A table of six attackers against five controls shows that no control is sufficient against all of them, and that every attacker has to be met by more than one.

The attacker of §1 already controlled the serving machines. This section goes one step back and asks who could get that far, who does not need to, and which control is directed against whom.

### Five levels of protection

RAND, a research institute in the United States, published a scale in 2024 that several developers of models refer to (§7). It names five security levels by the attacker that a protected system can stop. We know the report itself only through quotations, here in the wording of a later paper (Rinberg et al. 2025).

| Level | A system at this level can probably stop                                                                                                                             |
|:------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| SL1   | amateurs [Rinberg et al. 2025, Section 2.2 Model Weight Exfiltration]                                                                                                |
| SL2   | most professional attackers who act on opportunity, with moderate effort or without a particular target [Rinberg et al. 2025, Section 2.2 Model Weight Exfiltration] |
| SL3   | organised cybercrime or insiders [Rinberg et al. 2025, Section 2.2 Model Weight Exfiltration]                                                                        |
| SL4   | most standard operations of leading institutions with cyber capabilities [Rinberg et al. 2025, Section 2.2 Model Weight Exfiltration]                                |
| SL5   | most operations of highest priority by the most capable institutions, as a plausible claim [Rinberg et al. 2025, Section 2.2 Model Weight Exfiltration]              |

Five levels of protection. For the levels 1 to 4 the definitions say “likely”, for level 5 only that the claim is plausible.

A level is the judgement of experts about who would fail, and not a measured rate of failure. It is nevertheless useful, because it forces an organisation to say against whom it protects itself. Anthropic’s report of May 2025 on its own standard, called ASL-3, for example, names criminal groups, corporate espionage, and basic insiders [Anthropic 2025, ASL-3 report, Section 3.1 Threat modeling and risk assessment] among the attackers that the standard is meant to stop, and excludes sophisticated insiders and attackers of nation states [Anthropic 2025, ASL-3 report, Section 3.1 Threat modeling and risk assessment]. In the company’s own judgement of December 2026, keeping out the most capable attackers is unlikely to be feasible at present for any developer of leading models [Anthropic, December 2026 risk update, Section 1 Introduction].

**To remember.** A statement about security is complete only if it names the attackers it leaves out.

### Ordinary ways in

RAND’s public data list 31 ways of attack that are considered highly feasible [RAND 2026, SL3 repository, Achieving AI Model Weight Security Level 3 (SL3)]. By our count only four of them are specific to AI, such as flaws in the software for machine learning. The others exist in every large organisation: stolen passwords, known flaws that were not repaired, wrong settings, suppliers, bribes, and access to the building. One of the ordinary ways grows with the size of the operation: additional, less protected copies [RAND 2026, SL3 control data v1.5, ¶110]. The loss of a copy from a test machine does the same harm as the loss of the best protected one.

**To remember.** Most protection of weights is the ordinary security of an organisation, applied to every copy without exception.

### What each control does against whom

The table is our assessment and rests on the mechanisms explained in this lecture, not on measurements. *Protected memory* is explained in §3 and *signed builds* in §5.

| Attacker                              | Few readers, two people for exceptions           | Encryption                               | Limit on traffic              | Signed builds                                                | Protected memory                                          |
|:--------------------------------------|:-------------------------------------------------|:-----------------------------------------|:------------------------------|:-------------------------------------------------------------|:----------------------------------------------------------|
| Outsider with a stolen password       | refuses, if the account cannot read weights      | refuses, if this account receives no key | slows                         | no effect                                                    | no effect                                                 |
| Group that controls a serving machine | little effect, the machine is a permitted reader | no effect there, the machine has the key | slows and reveals             | hinders the start of other programs                          | hinders reading from outside the program, not from inside |
| Employee with access, acting alone    | refuses exceptions without a second person       | no effect for a permitted reader         | slows the network, not a disk | refuses a change by one person                               | hinders an operator of the machine                        |
| Supplier whose package was altered    | reduces what the program can reach               | no effect inside the job                 | slows and reveals             | refuses a file changed later, not one that the maker altered | no effect inside the program                              |
| Software agent with broad rights      | hinders, once the rights are made narrow         | no effect, if its job has the key        | slows and reveals             | hinders, if a person reviews                                 | no effect inside the program                              |
| State with years of preparation       | may hinder                                       | may hinder                               | slows                         | may hinder                                                   | may hinder, special physical attacks remain               |

Six attackers and five controls. “Refuses” means that the control, if it works as intended, does not permit this step. The attacker may find another one.

Three observations follow. First, no column is sufficient against everybody. Encryption, which appears in many public statements, has no effect against four of the six attackers once they act from a place that holds the key. Second, the limit on traffic has an effect in every row, but it only slows and sometimes reveals. It is the control for the case in which the others have failed. Third, the second row is the most difficult one. Whoever controls a program that may read the weights has passed most of the barriers, so this program deserves the most care.

RAND’s set of 262 controls for the third level

In 2026 RAND published 262 controls for the third level [RAND 2026, SL3 repository, Achieving AI Model Weight Security Level 3 (SL3)], selected from a general catalogue of the American standards institute NIST and supplemented by a text on weights for each. The set is meant to be implemented step by step within 6 to 12 months [RAND 2026, SL3 repository, Achieving AI Model Weight Security Level 3 (SL3)], which is an aim and not an experience. Every control is linked with the ways of attack that it concerns, on average 13 of 31.

The numbers of links must not be read as strength. Purchased services and equipment have 179 linked controls, and the copying of a model through its answers has seven. This does not show that the first is protected 26 times better. Other controls of the set mention such copying in their text, for example the filtering of outputs that could facilitate it [RAND 2026, SL3 control data v1.5, ¶105], but are not linked with it. RAND itself states that a covered threat means planned controls and not an eliminated risk [RAND 2026, SL3 repository, The SL3 Risk Mitigation Planner (sl3-controls-viewer.html)].

**To remember.** A catalogue helps to forget nothing. It does not say how well a control works, nor whether it has been introduced.

**To remember.** Go through the table row by row for your own organisation. A row without two independent entries that refuse, hinder, or slow is a gap.

## 3. Access, copies, and keys

**In short.** The first task is to reduce the number of people, programs, and copies. People rarely need the file, since most of them need a service that uses it. Encryption makes stored and transmitted copies worthless without the key, so the service that releases keys becomes the decisive point. On a machine that is permitted to read the weights, encryption no longer helps. There, protected memory is designed to exclude the operator of the machine, but it does not help against a fault in the program itself.

### Fewer readers

In the example, 200 servers have to read the weights. Their number follows from the traffic and can hardly be reduced. The number of people is a matter of design. A researcher who evaluates the model needs its answers, and an engineer who starts a new version needs permission to start a job that reads the weights. Neither needs the file.

Least privilege is the principle behind this: every person and every program has only the access that its task requires, and only as long as the task lasts. RAND’s controls express it for weights. Access is refused unless it was granted explicitly [RAND 2026, SL3 control data v1.5, ¶7], additional rights end after a fixed time [RAND 2026, SL3 control data v1.5, ¶8], and a job that may read weights may not for that reason copy them elsewhere [RAND 2026, SL3 control data v1.5, ¶7]. The last rule is the most important for large models, because reading cannot be avoided on hundreds of machines, whereas copying can. Deletion is separated in the same way: a job that writes checkpoints needs no right to delete the archive.

For the exceptions that remain, a second person has to agree, which is called dual authorization. One stolen account or one dishonest employee is then insufficient. The general catalogue of controls by the American standards institute NIST notes that two people can still act together, and names the rotation of this duty [NIST SP 800-53 Rev. 5, Control Enhancements] as a remedy. The rule works only if exceptions are rare. Somebody who receives a hundred requests a day is likely to approve them without reading (our judgement).

**To remember.** Give people services instead of files. Then a request for the file itself is rare enough to be examined by two people.

### Every copy

RAND asks for a current list of all copies: weights in operation, checkpoints of the training, adapted variants, copies in caches, and backups [RAND 2026, SL3 control data v1.5, ¶33]. A training run that saves its state every few hours for months produces hundreds of files (see Lecture 5.2 §7), and the last ones are worth nearly as much as the final model. A rule for deleting checkpoints is therefore also a rule of security. It must not destroy the record of the run, which is small and can stay (see Lecture 9.1 §5).

The list has a second use. If weights move only on a few known ways, from the training to the store and from the store to the serving machines, every other movement of a large file is a reason for an alarm.

**To remember.** A copy that nobody has listed is not protected by anybody. Know all copies, delete what is no longer needed, and let the others move only on known ways.

### What encryption achieves

With envelope encryption every file is encrypted with its own key, and this key is itself encrypted with a second one that never leaves a separate *key service*. A machine that wants to read the weights sends the encrypted file key to the service. The service examines who is asking, records the request, and returns the readable key or refuses.

In the example, a stolen disk or an intercepted transfer of the 1 TB is worthless without the key. The protection of 1 TB in many places has become the protection of a few dozen bytes in one place. The service can also be asked afterwards which machine received the key, and when. But each of the 200 serving machines receives it legitimately. Whoever controls one of them finds the weights readable in its memory, as assumed in §1.

RAND’s text asks for this separation, with keys managed apart from the data they protect [RAND 2026, SL3 control data v1.5, ¶85], and for a search for files of weights that are not encrypted [RAND 2026, SL3 control data v1.5, ¶85]. If a file has a key of its own, destroying this key deletes all encrypted copies at once, provided that no machine still holds the key or the readable weights.

**To remember.** Encryption protects against whoever obtains the file without the key, and not against whoever controls a machine that is entitled to the key.

### Protected memory

Confidential computing extends the protection to the running program. The processor and the GPU form a protected area. By its design, the operating system that manages the machine does not have the key to this memory [Asad and Grunseid 2026, Section 2.1 Trusted Execution Environments], so the operator of the machine cannot read the contents. In addition, the hardware signs a statement of the software that was loaded, which is called attestation. The key service can demand this statement and release the key for the weights only to a machine that has started the approved software.

This is valuable above all where the weights run on machines that somebody else operates. Three gaps remain. A program inside the area that has a fault, or that was altered before it was approved, reads the weights as before. The answers leave the area by design, so that §1 and §4 still apply. And the vendor NVIDIA excludes sophisticated physical attacks [NVIDIA, Secure AI whitepaper, Threats and Mitigations]. The measurements we hold concern the cost. How much protection is gained, they do not say, and one of them states expressly that it does not examine any security property [Asad and Grunseid 2026, Section 1.3 Scope].

Cost of protected memory

Each study compares the same workload on the same kind of machine with and without protection. The results differ widely, because hardware, software, and workload differ.

| Study                                       | Workload                                                             | Cost                                                                                                                                                                                           |
|:--------------------------------------------|:---------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| H100 and H200, one GPU (Zhu et al. 2024b)   | serving, 8 to 70 billion parameters                                  | less than 9% of the throughput on average [Zhu et al. 2024b, Section 4 Results]                                                                                                                |
| B200, 4 and 8 GPUs (Asad and Grunseid 2026) | serving with adapted settings and long answers                       | about 1.5% and 3% of the throughput [Asad and Grunseid 2026, Table 2]                                                                                                                          |
| B200, the same study                        | serving with unadapted software, or short answers after long prompts | 30 to 40% of the throughput [Asad and Grunseid 2026, Section 4 Summary of Results]                                                                                                             |
| B200, 8 GPUs, the same study                | training, 41 billion parameters, 16-bit numbers                      | 13% more time for a step [Asad and Grunseid 2026, Table 21]                                                                                                                                    |
| B200, 8 GPUs, the same study                | the same in 8-bit numbers                                            | 24% more time for a step [Asad and Grunseid 2026, Table 21]                                                                                                                                    |
| B300 (Yin and Wang 2026)                    | serving, four of five workloads with measured throughput             | 13.0% [Yin and Wang 2026, Table in Section 5.1 Workload-Dependent Serving Overheads] to 27.6% [Yin and Wang 2026, Table in Section 5.1 Workload-Dependent Serving Overheads] of the throughput |

In the last study, the fifth of these workloads, with a low and fixed rate of requests, lost 1.1% [Yin and Wang 2026, Table in Section 5.1 Workload-Dependent Serving Overheads]. A sixth, in which stored intermediate results are loaded back into the GPU, waited more than twice as long for the first token [Yin and Wang 2026, Table in Section 5.1 Workload-Dependent Serving Overheads]. Another model, served from a single GPU, was slower by a factor of 1.3 to 2.4 [Yin and Wang 2026, Section 5.1 Workload-Dependent Serving Overheads], depending on how many requests ran at once. The cost arises mainly where data pass between the processor and the GPU, or between GPUs, because they are encrypted there. Lost throughput means additional machines: the cluster of the example, with 1,600 GPUs, would need about 49 more at a loss of 3%, and about 610 more at 27.6%. No study we have read covers training on many servers.

> **Calculation.** Additional GPUs for the same service: Loss of 3%: 1,600 × (1 ÷ 0.97 − 1) = 49; Loss of 27.6%: 1,600 × (1 ÷ 0.724 − 1) = 610

**To remember.** Measure your own workload before you plan. In these three studies, the losses of throughput in serving range from about 1% to more than half.

**To remember.** Protected memory is designed against the operator of a machine. Against a fault in the program that reads the weights it does not help.

## 4. Checks of the answers

**In short.** Whoever controls a serving machine can hide data in the answers themselves, by choosing among words that are equally plausible. The limit on traffic does not see this, because the answers are expected. A second copy of the model can recompute which words were to be expected, and in one experiment this left less than half a percent of the hidden capacity. If it runs after the answers have left, such a check reveals a manipulation and does not prevent it. It limits what leaves only if rejected answers are held back and the attacker cannot influence the random numbers.

The third measure of §1 compared the outgoing bytes with the answers. What remains is the traffic that the comparison accepts, the answers. To hide a message in data that look ordinary is called steganography. The answers of a language model are suitable for it, because a question has many acceptable answers, and nobody can tell from a single one why this word was chosen and not another.

### Recomputing the answers

The choice of a word normally follows from the weights, the question, and random numbers. If the random numbers come from a source that the attacker cannot influence, and are recorded, a second, isolated copy of the model can calculate which tokens the first one had to produce, apart from small differences in rounding (see Lecture 7.6 §6). A token that the second copy considers impossible is marked.

A free choice among all tokens of a vocabulary carries about 16 bits [Rinberg et al. 2025, H.3 Threshold Selection and FPR-Information Trade-off]. For the answers of the example, this is 200 GB per day, or one copy in five days. It is an upper bound and not a realistic case, because such answers would be meaningless and every user would notice it. In an experiment with a model of 30 billion parameters, the tokens that a check accepted could carry less than 0.5% of this capacity [Rinberg et al. 2025, Abstract]. For the example this would mean at least 1,000 days, or 143 for the copy compressed 7-fold.

> **Calculation.** What the answers could carry: 100 billion tokens × 16 bits = 200 GB per day. 1,000 GB ÷ 200 GB = 5 days; 0.5% of 16 bits = 0.08 bits per token, or 1 GB per day; 1,000 GB ÷ 1 GB = 1,000 days, compressed 7-fold 143 days

The 1,000 days hold under several conditions. All answers are checked before they leave, those with a rejected token are held back, the checking copy and the random numbers are not under the control of the same attacker, the result carries over to a larger model, and the questions are ordinary ones. The condition on the random numbers is essential. An attacker who can choose them can send information while every token still looks probable [Rinberg et al. 2025, E.5 Assumption 5: The randomness used for inference is trusted and non-malleable], and the second copy would confirm each of them. A serving machine under the attacker’s control must therefore not draw its own random numbers. The authors call it an open question [Rinberg et al. 2025, Section 5.3 Theoretical Exfiltration Limitations, ‘Tightness of the bounds’] how much freedom remains if the attacker also chooses the questions.

**To remember.** In one experiment, a check by recomputation left very little room for hidden messages. This holds only if every answer is checked by a copy that the attacker does not control, if the attacker cannot choose the random numbers, and if rejected answers do not leave.

### Dealing with marked tokens

No check is free of false alarms. The authors give a rate of less than 1% of honest tokens in one place of their paper and of 0.01% in another. For the example, this would be up to a billion marked tokens per day, or ten million, without any attack. A single mark therefore proves nothing. The marks have to be counted for each user, each machine, and each version of the program, and an unusual accumulation calls a person, who can isolate the machine.

The authors state themselves that their method does not prevent the theft of weights and only reveals hidden messages [Rinberg et al. 2025, Section 8 Discussion]. The operator can evaluate the marks later, or let only accepted answers pass and have the others produced again [Rinberg et al. 2025, Section 8 Discussion]. Only the second use enforces the 1,000 days, and it delays honest answers too (our reasoning). The method also costs compute, because the second copy has to read every answer, although this is much more efficient than producing it [Rinberg et al. 2025, Section 8 Discussion]. A random sample is cheaper still, but recognises a small manipulation later.

Cryptographic proofs of an answer

A *proof of inference* goes further than recomputation. The operator publishes a fingerprint of the weights, and for every answer a program produces a file that shows that exactly these weights produced this answer. Anybody can check it without the weights and with little compute [Rinberg et al. 2026 (Anthropic), provable inference, Our system: FlashProve]. In November 2026, Anthropic published a prototype for research [Rinberg et al. 2026 (Anthropic), provable inference, Limitations] together with authors from universities. All of the following values are the authors’ own.

With Llama 4 Maverick, a model of 400 billion parameters, one H100 GPU proves 39.1 tokens of the answers per second [Rinberg et al. 2026 (Anthropic), FlashProve report, 6. Implementation: running a 400B model on one GPU]. At this rate, measured on a model with less than half as many weights, all answers of the example would require about 29,600 GPUs, 18.5 times the number that serves the model. Only a sample could be proved. The answers are sent first and proved afterwards, so that a proof does not keep a manipulated answer from the user, and only ensures that it is detected [Rinberg et al. 2026 (Anthropic), FlashProve report, Appendix: post-hoc verification &amp; non-determinism]. Moreover, the prototype covers at most 1,024 tokens and only answers without random choice.

> **Calculation.** Proofs for all answers of the example: 100 billion tokens ÷ 86,400 seconds = 1.16 million tokens per second; ÷ 39.1 tokens per second for each GPU = 29,600 GPUs; ÷ 1,600 GPUs of the cluster = 18.5 times

A proof shows which weights were used. It does not show that they are still secret: a copy that leaves by another way is unaffected (our reasoning).

**To remember.** Proofs are useful for somebody who has no access to the weights, such as an auditor. An operator who checks its own machines can recompute at a much lower cost.

**To remember.** A check after the answers have left reveals and does not prevent. Only holding back rejected answers limits the loss. Decide beforehand which accumulation of marks calls a person, and what this person may switch off.

## 5. From source code to a running job

**In short.** A program that reads the weights consists of the laboratory’s own code and of many packages by others. Between the change of a line and the running job lie seven steps, and at each of them something can be exchanged. Signatures and hashes make such an exchange visible, provided that the next step checks them and refuses what does not fit. They do not reveal a harmful content that was properly approved, a build machine under foreign control, or a stolen signing key.

The second row of the table in §2 showed that a program with permission to read the weights is the most sensitive point. How can the laboratory know that the program that runs is the one it has written?

### Two public cases

Both cases concern packages for Python and are told by the affected projects or by the operator of the package index.

*A name with two sources.* In December 2022, preliminary versions of PyTorch used a package that the project distributed itself. Somebody registered a package with the same name [PyTorch 2022, nightly dependency incident, The Background] in the public index, and the installation program preferred the public one. Machines that installed a preliminary version received a package that sent sensitive data to the outside [PyTorch 2022, nightly dependency incident, The Background]. The missing control was a fixed source for each package. The project changed the name and reserved it in the public index [PyTorch 2022, nightly dependency incident, Steps taken towards mitigation].

*A stolen permission to publish.* In spring 2026, two widely used packages appeared in versions with harmful code that collected access data [PyPI 2026, LiteLLM and Telnyx incident, What happened with LiteLLM and telnyx?], because a key for publishing had been exposed. One of them could be obtained for 2 hours and 32 minutes [PyPI 2026, LiteLLM and Telnyx incident, What is PyPI doing to mitigate malware?] and was downloaded more than 119,000 times [PyPI 2026, LiteLLM and Telnyx incident, What is PyPI doing to mitigate malware?]. The index estimates that 40 to 50% of the installations of this package [PyPI 2026, LiteLLM and Telnyx incident, What is PyPI doing to mitigate malware?] simply took the newest version. As remedies it names a file with the hashes of all packages and a waiting period of some days for new versions, which gives others time to discover harmful code [PyPI 2026, LiteLLM and Telnyx incident, Dependency Cooldowns]. The waiting period needs an exception for urgent repairs of security flaws.

**To remember.** Decide yourself which version of a foreign package enters, from which source, and when. “The newest” leaves this decision to others.

### One program, seven steps

In the example, an engineer changes one line of the serving program. The table follows this change to the running job. The arrangement is typical, not that of a particular company.

| Step        | What happens                                                                    | What is checked, and against what                                                       |
|:------------|:--------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------|
| 1\. Change  | the engineer signs the commit                                                   | the signature, against the list of staff keys                                           |
| 2\. Review  | a second person reads and approves                                              | that the author and the reviewer are two people                                         |
| 3\. Build   | a separate machine fetches this commit and all packages, and builds the program | every package, against its hash in the *lock file*, which lists the exact versions      |
| 4\. Store   | the build machine signs the program together with a statement of its origin     | the signature, against the key of the build machine                                     |
| 5\. Start   | the cluster is asked to run the program                                         | the signature and the statement: built by the right machine, from a reviewed commit?    |
| 6\. Key     | the machine asks for the key of the weights                                     | the signed statement of the loaded software (§3), against the list of approved programs |
| 7\. Weights | the job loads the 1 TB                                                          | the signature of the release, against the hashes of all files                           |

The way of one change, with the points at which signatures and hashes are checked.

Step 6 presupposes machines with protected memory (§3). Step 7 costs time. Hashing 1 TB takes about 8 minutes in one process, and 8 seconds if 64 processes share the files and the storage is fast enough.

> **Calculation.** Hashing the weights: 1,000 GB ÷ 2 GB per second (assumed) = 500 seconds = 8 minutes; Divided among 64 processes: 8 seconds

The statement in step 4 is called provenance. It says from which commit, with which packages, and on which machine the program was built. The specification SLSA grades builds by how difficult it is to forge this statement: at the first level it merely exists, at the second a central build platform signs it [SLSA v1.2, build track, Build: Track Basics], which reveals later changes, and at the third the platform itself is hardened [SLSA v1.2, build track, Build: Track Basics] against interference during the build. NIST’s catalogue has a control for step 5, which prevents the installation of software without a verified signature [NIST SP 800-53 Rev. 5, CM-14 SIGNED COMPONENTS].

**Figure 2.** The seven steps, and the step at which an alteration is noticed. An alteration is refused at the first step that compares the altered thing with something the attacker could not change. *Try:* choose “the build machine itself” or “a package, by its own maker”. All seven checks succeed, and the program runs. *Simplified:* every check is carried out and cannot be bypassed, and the list of step 6 is filled automatically from signed programs.

Four alterations in Figure 2 are refused, each at a different step. If somebody exchanges a package after the lock file was written, step 3 refuses it. A program exchanged in the store fails in step 5, a changed operating system in step 6, and exchanged weights in step 7. A signature that nobody checks has no effect: if the cluster starts unsigned programs “as an exception”, steps 1 to 4 were in vain.

Three alterations pass all steps, because every signature is genuine and the list of step 6 follows the signatures:

- *The maker of a package has built the harm in.* The hash in the lock file is then the hash of the harmful package. SLSA says expressly that its controls cannot directly prevent this [SLSA v1.2, threats, Software producer intentionally creates a malicious revision of the source]. What helps are fewer packages, a waiting period, and few rights for the finished program.
- *The build machine is controlled by an attacker.* It signs what it has built. A second, independent build of the same commit reveals the difference, if the build always gives the same result (our proposal for the most sensitive programs).
- *The signing key was stolen.* All its signatures are doubtful from the moment of the theft. The key has to be withdrawn and the programs signed again. Special hardware that uses keys and never reveals them makes this theft more difficult, and a list of approved programs that is kept separately from the signatures refuses the forged program in step 6.

An older version with a known fault also has a genuine signature. The list therefore has to exclude withdrawn versions.

**To remember.** A signature shows with which key a file was signed, and that it has not changed since. It is useful only where the next step refuses unsigned files, and it says nothing about whether the approved content is good.

Model files that can contain programs

Files with weights come from outside as well, for example when a public model is compared with one’s own. The common Python format *pickle* describes how objects are rebuilt, and this description may call functions. Loading such a file, its deserialisation, can therefore start a program. The format safetensors was made to avoid pickle [Hugging Face, safetensors README, Yet another format ?] and contains only numbers and their description.

In a study of 2025, about 45% of the frequently downloaded repositories [Kellas et al. 2025, 3.1. Study of Pickle Models on Hugging Face] on Hugging Face contained pickle files. Two programs that search for known harmful patterns missed 10.7% and 47.6% of 84 harmful files. A loading program that permits only a fixed list of functions missed none of them, but refused 37.7% of 252 harmless files [Kellas et al. 2025, Table 2]. The result holds for these files and proves nothing about others.

**To remember.** Accept foreign weights only in a format that cannot execute anything. Convert others once, on an isolated machine without access data. Program code that is supplied with a model is a foreign package like any other.

### Data as an input

Training data also enter the pipeline from outside, and somebody can place material in them in order to change the behaviour of the model. This is called data poisoning. A planted behaviour that appears only at a certain trigger is a backdoor. One might expect that a very large data set dilutes such material. In an experiment with models of 0.6 to 13 billion parameters this did not happen: 250 documents were sufficient at every size, whereas 100 were not [Souly et al. 2025, Section 3.2 Experimental Results, ‘As few as 250 documents can backdoor large models for…]. For the largest model, this was 0.00016% of the data [Souly et al. 2025, Section 3.2 Experimental Results, ‘As few as 250 documents can backdoor large models for…]. The planted behaviour was simple, and the authors did not examine whether it survives the later training for safety [Souly et al. 2025, Section 6 Discussion and Conclusion, ‘Persistence of backdoors after post-training’].

Hashes help against one part of the problem, data that are exchanged after somebody has examined them. A stored copy with a hash of every file, as in the record of Lecture 9.1 §2, reveals this. It does not help if the material was already there when the data were chosen. We know of no published filter that finds planted material in general. What remains is to know the origin of each source (see Lecture 9.7), to restrict who may add data, and to be able to say which checkpoints have read a source.

**To remember.** Do not rely on the size of a data set as a protection. Fix the contents with hashes, and keep the connection between each checkpoint and its data, so that a source found later can be traced.

## 6. Insiders and agents

**In short.** An insider begins with the access that an outside attacker has to obtain. Controls against insiders limit what one party can do alone, record what was done, and reduce the number of parties with access. The same reasoning applies to software agents that work on a laboratory’s own systems. They are more numerous and faster than employees, and threats of dismissal do not deter them. Two outside tests of 2026 found ways around the monitoring of such agents, and one of them found agents that could start jobs with access to weights.

### People

Most employees with access are honest, and a security programme that treats all of them as suspects damages the trust on which it depends.

Suppose that one person in 10,000 would misuse access. If 50 employees may read the weights, the chance that such a person is among them is 0.5%. If 5,000 may read them, it is 39%. The rate is invented, but the conclusion does not depend on it: the number of people with permanent access is a quantity that the laboratory can choose.

> **Calculation.** Chance of at least one dishonest person: Assumed: 1 in 10,000, independently; 50 people with access: 1 − 0.9999^50 = 0.5%; 5,000 people: 1 − 0.9999^5,000 = 39%

Three further controls come from ordinary security practice and appear in RAND’s set. A person is examined before receiving access, with checks adapted to the risk of the position [RAND 2026, SL3 control data v1.5, ¶56]. Tasks are divided, so that nobody can carry out and approve the same action. And a group from security, law, personnel, and infrastructure [RAND 2026, SL3 control data v1.5, ¶55] assesses unusual events, with regard to law and privacy [RAND 2026, SL3 control data v1.5, ¶55].

Two public cases show what such controls have to cover.

- *An employee.* According to the evidence in court, the former engineer of Google mentioned in §1 copied the documents over about a year [US Department of Justice, Ding verdict, ¶7]. They concerned hardware and software for training and serving large models [US Department of Justice, Ding verdict, ¶8], and not weights. The account is that of the prosecution. The case belongs to the row of small secrets in §1: records of who opens and copies what can reveal it, a limit on traffic cannot.
- *Employees of suppliers.* Anthropic reports that in April 2026 a few contract workers of firms that label data used a flaw in a platform to obtain a key and reach models outside their tasks [Risk Report: August 2026, Section 4.5.8.2 Incidents related to our classifiers and access controls]. This way had been usable for several weeks [Risk Report: August 2026, Section 4.5.8.2 Incidents related to our classifiers and access controls]. The company learned of it from outside, and ended the access within 90 minutes [Risk Report: August 2026, Section 4.5.8.2 Incidents related to our classifiers and access controls]. By its own investigation, the access reached only conversations with models without safeguards, and no weights [Risk Report: August 2026, Section 4.5.8.2 Incidents related to our classifiers and access controls]. The staff of suppliers thus belong to the insiders, and their access needs the same limits.

**To remember.** Reduce the number of people with permanent access before you invest in observing them. Include the staff of suppliers.

### Software agents

Agents that write programs, start jobs, and operate machines receive access of the kind that employees have. Google DeepMind’s strategy of 2026 therefore plans for some of them as if they were insiders. It treats certain agents as untrusted and assumes that they pursue a harmful aim, such as the theft of the model [Phuong et al. 2026, Section 1 Introduction]. This is an assumption for planning. The same paper states that current models are neither strategic nor seriously misaligned [Phuong et al. 2026, Section 1 Introduction].

The controls are the same as for people, but three conditions differ:

- *Agents resemble each other.* Employees who examine one another have different interests and habits. Agents can be many identical copies [Phuong et al. 2026, Section 1 Introduction]. If one of them approves the request of another, this is not an approval by a second party (our reading).
- *They produce more than people can read.* Controls that rely on examination by people could quickly become too expensive [Phuong et al. 2026, Section 1 Introduction].
- *Deterrence is absent.* Dismissal or prosecution means nothing to them.

For this reason, the enforced limits come first: an identity of its own for every agent, narrow rights, and no access to the key of the weights. How the program of an agent is isolated, and which incidents occurred in 2026 at Anthropic, OpenAI, and other organisations, is described in Lecture 6.4 §4. Lecture 9.9 treats what agents may do in research.

### Two outside tests

In 2026, METR, an organisation that evaluates models, examined the controls on agents at two companies. The tests differ in scope and must not be compared. Lecture 8.5 §7 gives their results for the monitoring. At Anthropic, two of its researchers worked inside the company from October to December. They found many relatively simple ways in which widely used agents could avoid their monitoring, if they tried [Independent Assessment of Anthropic’s Agent Control and Moni, Overview]. Agents for work on pretraining and fine-tuning could start jobs with direct access to the weights of leading models [Independent Assessment of Anthropic’s Agent Control and Moni, Internal agents and infrastructure, ‘Agent ensembles’]. Whether an agent would want to do this was not part of this test [Independent Assessment of Anthropic’s Agent Control and Moni, Overview]. A parallel assessment by METR considered it plausible that models would try to undermine human control in some realistic situations, on evidence that was not decisive [Independent Assessment of Anthropic’s Agent Control and Moni, Overview]. In early December, most of the weaknesses were partly repaired, and none completely [Independent Assessment of Anthropic’s Agent Control and Moni, Blocking classifier robustness, ‘Vulnerabilities’].

At OpenAI, employees of METR and Redwood Research found several new weaknesses in the monitoring of agents [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶4], as it was up to 21 July. The company says that most of them have been repaired [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶6], which the testers have not examined [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶6]. The short public report does not discuss access to weights, so nothing follows from it about such access.

For the design, both reports support the same conclusion (ours). A monitor that observes agents is a program that can be avoided. A job that has no right to read the weights does not depend on it.

**To remember.** Treat an agent as an insider with narrow rights. Do not count the approval by a similar agent as a second person, and rely on missing rights before you rely on monitoring.

## 7. Published frameworks and reports

**In short.** Six companies have published what they intend to do for the security of weights, and in part what they do already. A promise, a recommendation to others, and a report of something done are different statements. In the texts considered here, the reports are the companies’ own accounts, and none gives the value of a limit on traffic or the number of people with access. The table presents all six in the same form, and it is not a ranking.

### Reading such a text

Four questions help. *Who is bound?* A company can commit itself or say what the whole industry should do. *When does it apply?* Many promises begin only when a model reaches a certain ability. *What is stated?* A named control, an aim, or an argument that will be presented later. *Who has examined it?* An outside auditor, a committee of the company, or nobody.

The table is ordered alphabetically and shows the state of our copies of 24 December 2026. The texts answer different questions, so an absent statement does not show that a control is absent.

| Company         | Promised or recommended                                                                                                                                                                                                                                                                                                                                                                                                         | Reported as done, by the company itself                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | Attackers named                                                                                                                                 |
|:----------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------|
| Anthropic       | *Policy, version 3.4, July 2026.* Plan for models that help with known biological and chemical weapons: maintain or improve the protection of its standard ASL-3 [Responsible Scaling Policy, 1. Our Recommendations for Industry-Wide Safety]. Recommendation to the industry for higher thresholds: roughly level 4 of RAND [Responsible Scaling Policy, 1. Our Recommendations for Industry-Wide Safety]                     | *Risk report, August 2026.* Limits on the rate of outgoing traffic [Risk Report: August 2026, Section 6.4.1 Overview], and approval by a second employee [Risk Report: August 2026, Section 6.4.1 Overview]. Some parts of the infrastructure may be better defended than others [Risk Report: August 2026, Section 6.4.1 Overview]. For reasons of security, the public version omits caveats on six of the listed controls [Risk Report: August 2026, Section 6.4.1 Overview], and the company sees the gap between the attackers it attracts and those it can stop at risk of widening [Risk Report: August 2026, Section 6.4.1 Overview]. *December 2026.* Restricted clusters for its most sensitive models [Anthropic, December 2026 risk update, Section 3.2.3 Risk assessments for internal training and deployment] | non-state actors and simple insiders [Risk Report: August 2026, Section 6.4.1 Overview]. Excluded: sophisticated insiders and states            |
| Google DeepMind | *Framework, version 3.1, April 2026.* Recommended levels by ability of the model, from 2+ [Google DeepMind 2026, FSF v3.1, Section 2.2.1 Chemical, Biological, Radiological or Nuclear] to 3 [Google DeepMind 2026, FSF v3.1, Section 3.2.2 ML R&amp;D Critical Capability Levels] and 4 [Google DeepMind 2026, FSF v3.1, Section 3.2.2 ML R&amp;D Critical Capability Levels] for models that speed up or automate AI research | *Report on Gemini 4 Argon, October 2026.* RAND’s level 2 as a basis, with additions [Gemini 4 Argon Frontier Safety Framework Report, 6. Security Mitigations], on the way to level 3 [Gemini 4 Argon Frontier Safety Framework Report, 6. Security Mitigations]. Most work passes through interfaces that limit what can be done with weights [Gemini 4 Argon Frontier Safety Framework Report, 6. Security Mitigations]                                                                                                                                                                                                                                                                                                                                                                                                    | insiders and well-equipped attackers that are not states                                                                                        |
| Meta            | *Framework, version 2.1, October 2026.* Stricter control of access to weights [Meta Superintelligence Scaling Framework, Section 3.3 Risk Thresholds] for models of high risk, and an overview of weight security [Meta Superintelligence Scaling Framework, Meta Superintelligence Scaling Framework] in its reports                                                                                                           | *The same text.* A basic set of controls against theft and alteration [Meta Superintelligence Scaling Framework, Meta Superintelligence Scaling Framework] for the models released under the framework, without naming them                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | internal and external ones, without grades                                                                                                      |
| Microsoft       | *Framework, February 2026.* For models of high risk, encrypted weights and simulated attacks, among others [Frontier Governance Framework, Security measures]. For critical risk, practices still have to mature [Frontier Governance Framework, Security measures]                                                                                                                                                             | the framework does not say which of these practices are in place, and we hold no separate report                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | most groups of cybercrime, and insiders [Frontier Governance Framework, Security measures]                                                      |
| OpenAI          | *Framework, version 2, April 2025.* Practices required for models of high capability [OpenAI 2025, Preparedness Framework v2, C.3 Security controls], among them least privilege and outside audits                                                                                                                                                                                                                             | *System card of GPT-6.3 Astra, December 2026.* Unreleased weights encrypted, approval by several people and detailed records [GPT-6.3 Astra System Card, Section 2.2.9 Security Controls], and detection of attempts to remove weights [GPT-6.3 Astra System Card, Section 2.2.9 Security Controls]. Outgoing traffic restricted [GPT-6.3 Astra System Card, Section 2.2.9 Security Controls], to contain agents in training and evaluation. *Governance framework, copy without date.* Audits by a common standard [OpenAI, Frontier Governance Framework, ¶156]                                                                                                                                                                                                                                                            | external and internal ones [OpenAI 2025, Preparedness Framework v2, C.3 Security controls], without grades                                      |
| xAI             | *Framework, June 2026.* A documented aim that names the attackers [xAI Frontier Artificial Intelligence Framework, 2.4. Security mitigations], reviewed every year                                                                                                                                                                                                                                                              | *The same text.* Encryption, access by role, and monitoring in real time [xAI Frontier Artificial Intelligence Framework, 2.4. Security mitigations], supported by audits by a common standard [xAI Frontier Artificial Intelligence Framework, 2.4. Security mitigations]                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | insiders, capable non-state actors, and states [xAI Frontier Artificial Intelligence Framework, 2.4. Security mitigations], in the promised aim |

Public statements of six companies on the security of weights.

The sources are (Responsible Scaling Policy) (Risk Report: August 2026) (Anthropic, December 2026 risk update) for Anthropic, (Google DeepMind 2026, FSF v3.1) (Gemini 4 Argon Frontier Safety Framework Report) for Google DeepMind, (Meta Superintelligence Scaling Framework) for Meta, (Frontier Governance Framework) for Microsoft, (OpenAI 2025, Preparedness Framework v2) (GPT-6.3 Astra System Card) (OpenAI, Frontier Governance Framework) for OpenAI, and (xAI Frontier Artificial Intelligence Framework) for xAI.

Read as a whole, the table shows similar controls: encryption, few readers, approval by a second person, and monitoring. In the texts we hold, Anthropic reports a limit on the rate of outgoing traffic and OpenAI restrictions on this traffic for the containment of agents, while Microsoft names limited bandwidth as a likely requirement for models of critical risk [Frontier Governance Framework, Security measures].

**To remember.** Read the verb first: “will”, “recommend”, and “have implemented” are three different statements. Then look for the date, and for the attackers that are named or excluded.

### What the statements do not show

*A level is not a list of controls.* Google DeepMind states that its levels refer to RAND’s aims and principles, and not to RAND’s concrete measures [Google DeepMind 2026, FSF v3.1, Section 2.1.1 Security Mitigations]. “Level 3” thus does not mean that the 262 controls of §2 are in place.

*Some statements are conditional or not binding.* Google DeepMind writes that its recommendations work only if the entire field applies them [Google DeepMind 2026, FSF v3.1, Section 2.2 Misuse Capability Levels]. Anthropic calls the goals of its separately published roadmap public goals and not firm commitments [Responsible Scaling Policy, Introduction]. It also cannot commit itself alone to its recommendations for the industry [Responsible Scaling Policy, Introduction], whereas its previous policy had promised protection regardless of what other developers do [Responsible Scaling Policy, Introduction].

*Effects are rarely stated.* Anthropic writes that tests indicated a significantly increased difficulty of attacks [Anthropic, December 2026 risk update, Section 3.2.3 Risk assessments for internal training and deployment] on its restricted clusters, and gives no measure. In the same report it states that it delayed its next large training run by at least six weeks [Anthropic, December 2026 risk update, Section 3.2.1 Delaying our next major pretraining run], in order to strengthen the protection of its weights and for work on alignment. This is the company’s own statement, and a delay does not prove an effect.

An independent examination of the safety frameworks of twelve companies, which cover much more than security, found vague commitments that make it difficult to determine whether they have been kept [Stelling et al. 2025, Abstract]. It ended before February 2026 [Stelling et al. 2025, Section 4.1 Provider Selection], so most of the versions in the table are later than those it examined.

**To remember.** From a published text one learns what a company is willing to say about itself at one date. How well the weights are protected, it does not show.

## 8. Noticing and recovering

**In short.** A theft is noticed through traffic, accesses, or programs that do not fit the expected picture. The first measures cut the way out and preserve the records. Afterwards, keys, programs, and machines can be replaced from signed sources, but a stolen copy of the weights cannot be called back. A test with a worthless file of the same size shows whether the alarm leads to the measure.

Every control of this lecture can fail. Lecture 9.5 describes how an organisation responds to incidents in general (§4) and compares published cases (§5). We hold no account of an organisation that recovered from the theft of its weights, so the table is our advice, derived from the previous sections.

| Sign                                                                                  | What it may mean                                      | First measure                                                |
|:--------------------------------------------------------------------------------------|:------------------------------------------------------|:-------------------------------------------------------------|
| The daily total is exceeded, or traffic cannot be explained (§1)                      | data leave the serving machines                       | slow or close the connection, preserve its records           |
| The key service receives a request from an unknown machine or at an unusual time (§3) | a copy of the encrypted file is in use elsewhere      | refuse, and block the account                                |
| A large file of weights appears where the list has none (§3)                          | an unprotected copy, by carelessness or on purpose    | remove access, find out who made it and who read it          |
| A machine or a user collects many marks (§4)                                          | hidden data in the answers, or a fault of the program | isolate the machine, compare it with a freshly installed one |
| A program without a valid signature tries to start (§5)                               | an exchanged program, or a bypassed procedure         | refuse, and examine how it came there                        |

Signs of an attack on weights, and first measures.

Several of the signs often have harmless causes, such as a faulty program or a careless colleague. The first measure is nevertheless the same, because it can be reversed, whereas a completed copy cannot. The authority to close a connection has to be settled before the incident (see Lecture 9.5 §4).

### What can be restored

After the first measures, the question is what may still be trusted.

- *Keys and access data* that were on an affected machine count as known to the attacker. They are replaced, and the old ones withdrawn. If a signing key is among them, everything it has signed since then is doubtful.
- *Programs and machines* are not repaired but installed again from sources whose signature was checked. This is possible only if a list of approved programs and their hashes exists outside the affected system.
- *Weights that may have been altered* are compared with the signed hashes, or loaded again from the store.
- *Weights that may have been copied* cannot be restored to secrecy. New keys do not help, because the attacker has the readable file. What remains is to assume the loss, to inform those who are affected and the authorities, and to assess what the model can do without its safeguards.

**To remember.** Replace keys, reinstall programs from signed sources, and compare weights with their hashes. For a stolen copy there is no repair, so the alarm has to come before it is complete.

### A test of all controls together

Single controls can all be present and nevertheless fail together, for instance because an alarm reaches nobody at night. RAND’s set requires tests with realistic scenarios [RAND 2026, SL3 control data v1.5, ¶22], among them theft by an insider. For the example we would proceed as follows. A file of 1 TB with random numbers is stored like the weights. A team that is authorised in writing tries to transfer it to a permitted target outside, while only the management knows about it. Afterwards two times and one amount are recorded: when the transfer began, when somebody understood it, and how much had left by then.

**To remember.** Test with a worthless file of the real size. Measure how much has left when the first person acts.

## 9. Summary

**In short.** Name the attacker, reduce readers and copies, limit what can leave, run only signed programs, and practise the response. No control is sufficient alone, and the effect of all of them together has not been measured publicly.

- **Size and time.** 1 TB can leave over one link in 80 seconds. Under a limit just above the need of the service it takes about a day, and under a daily total with an alarm ten days. Compression shortens both.
- **Choice of a limit.** The rate follows from the busiest hour, the total from the busiest day, and both are adjusted to the demand.
- **What size does not protect.** Compressed copies, small secrets, permitted ways, and people with a disk.
- **Encryption** protects a file until a permitted machine opens it. The key service decides which machine that is.
- **Signatures** reveal exchanged programs and weights if the next step checks them. Harmful content with a genuine signature passes.
- **Insiders and agents.** The number of parties with access is a choice, and one agent does not control another of its kind.
- **Published texts** contain promises, recommendations, and reports. They have to be read separately.
- **After a theft**, keys and programs can be replaced, but not the secrecy of the weights.

For a laboratory that begins, we would introduce the controls in this order (our advice, not tested as a whole):

| Order | Measure                                                           | Reason                                          |
|:------|:------------------------------------------------------------------|:------------------------------------------------|
| 1     | list of all copies, and deletion of those not needed              | everything else presupposes the list            |
| 2     | access for jobs instead of people, a second person for exceptions | closes many simple ways in                      |
| 3     | encryption with a separate key service                            | makes lost copies worthless                     |
| 4     | gateway, limit on the rate, daily total with an alarm             | gives time if the first three fail              |
| 5     | fixed packages, signed builds, refusal of unsigned programs       | protects the programs that may read the weights |
| 6     | a test with a worthless file, repeated after changes              | shows whether the alarm reaches somebody        |

## 10. Open questions

- **How much does a set of controls lower the chance of a theft?** No public data connect the two. Repeated tests with worthless files, evaluated in the same way by several laboratories, would be a beginning.
- **How far can large models be compressed if decompression may be slow?** The accuracy was measured for models of up to 7 billion parameters.
- **Can a public service show that its answers carry no hidden data?** Recomputation was tested with models of up to 30 billion parameters, and not on the traffic of a whole fleet with its rounding differences.
- **Will size continue to help?** Smaller models with more output shift the ratio of weights and answers against the defender. The author of the proposal of 2024 later wrote that it looks somewhat less compelling [Greenblatt 2024, Appendix: BOTEC for generated tokens vs parameters for GPT-6] for this reason.
- **What is a second person if both parties are agents?** Whether two different models judge independently would have to be measured.

## 11. Check yourself

**Explain**

1.  A colleague says: “Our weights are safe, because all files are encrypted.” Which attackers does this stop, and which not?
2.  Why does the limit of §1 protect the weights of a large model, but not the recipe for its training?

**Estimate**

3.  A model has 300 GB. Its service sends 20 billion tokens per day, with four bytes for each, and the busiest hour needs three times the average. Choose a limit on the rate and a daily total. How long does one copy take under each of them, if the answers continue to flow under the daily total?
4.  How long does it take under the daily total if the weights are compressed 7-fold? What follows for the alarm?

**Diagnose**

5.  A cluster refuses every program without a valid signature. Nevertheless a harmful program runs on it, with a valid signature. Name three possible explanations.
6.  A hash is stored beside each checkpoint in the same store. Which of these does it reveal: a damaged transfer, a flipped bit, a checkpoint exchanged by an attacker?
7.  A framework says: “We recommend level 3 for models of this ability.” What do you know about the controls of the company?

**Decide**

8.  An engineer lets an agent write a change and approves it alone. Does this satisfy the rule of two people? What would you require?
9.  The daily total is exceeded on a Saturday night. The person on duty suspects a successful advertising campaign. What should happen first?

Answers

1.  Encryption protects against whoever obtains a disk, a backup, or a transfer without the key. It does not protect against somebody who controls a machine or an account that is entitled to the key, for example a serving machine or an employee with access (§3).
2.  The calculation divides the size of the file by the traffic that remains. A recipe has a few megabytes, far less than any limit made for weights. It is protected by few readers and by records of access (§1).
3.  20 billion × 4 bytes = 80 GB per day, or 7.4 Mbit/s on average and 22 Mbit/s in the busiest hour. A limit of 30 Mbit/s leaves a reserve. At this rate, 300 GB take 22 hours. A daily total of 100 GB leaves 20 GB beside the answers, and a copy takes 15 days. Other reserves are possible, and the result changes with them (§1).
4.  300 ÷ 7 = 43 GB, and at 20 GB per day about 2 days. An alarm that is examined only on working days comes too late at a weekend (§1).
5.  The harm was already in a package whose maker signed it, or in a commit that both people overlooked. The build machine was controlled by an attacker. The signing key was stolen (§5).
6.  The first two. An attacker who can exchange the checkpoint can exchange the hash as well. A signature is necessary, or a hash that is kept elsewhere (Background, §5).
7.  Nothing. It is a recommendation, possibly to the whole industry. Look for a report of what was introduced, with its date (§7).
8.  No. The agent acts for the engineer, so one party has made and approved the change. SLSA names as a remedy the review by two people even if a program is the author [SLSA v1.2, threats, Use a robot account to submit change]. One more person has to approve, who did not give the agent its task (§6).
9.  The connection is slowed, and the records are preserved. Then the bytes are compared with the answers that the gateway has passed on. If they agree, the campaign is a plausible explanation, and the total is raised. The slower service of an hour can be repaired, a completed copy cannot (§1, §8).

## 12. Limits of the evidence

**The example is invented.** The size of the service is close to a published one, but the peak, the busiest day, and the reserve are our assumptions. The conclusion that weights are large compared with the answers of a day depends on the ratio of the two. A model of 100 GB with the same traffic would have a tenth of the protection.

**Levels, lists, and tables are judgements.** RAND’s levels and ways of attack come from experts. The table of §2 and the signs of §8 are ours. None of them has been tested as a prediction.

**Measurements are far below the size of the example.** Compression was measured up to 7 billion parameters, recomputation of answers up to 30 billion, and poisoning up to 13 billion. The costs of protected memory come from single servers.

**Organisations report about themselves.** The reports of §7 are accounts by the companies. The two outside tests of §6 concern the monitoring of agents, and not the protection of weights as a whole. None of our sources reports the theft of the weights of a leading model. This is weak evidence that none has occurred, because a theft may remain unnoticed, and a victim may have reasons to be silent.

**Not available to us.** RAND’s reports of 2024 and 2026 are known to us only through its public data and through quotations in other texts.

Evidence for the main statements

| Statement                                         | Source                                   | Kind of source                                     | Year         |
|:--------------------------------------------------|:-----------------------------------------|:---------------------------------------------------|:-------------|
| Traffic of a published fleet                      | DeepSeek                                 | the operator’s own statistics                      | 2025         |
| Limits enforced in hardware for the highest level | Security Level 5                         | draft of a standard                                | 2026         |
| Compression to 1.15 bits                          | Brown et al.                             | measurement, 1.5 billion parameters                | 2026         |
| Levels of protection                              | RAND, quoted by Rinberg et al.           | judgement of experts                               | 2024, 2025   |
| 262 controls and 31 ways of attack                | RAND                                     | judgement of experts, public data                  | 2026         |
| Costs of protected memory                         | three studies                            | measurement on single servers                      | 2024 to 2026 |
| Hidden capacity after a check                     | Rinberg et al.                           | experiment, 30 billion parameters                  | 2025         |
| Rate of cryptographic proofs                      | Anthropic with authors from universities | the authors’ own measurement                       | 2026         |
| Cases with packages                               | PyTorch, Python Package Index            | accounts of those concerned                        | 2022, 2026   |
| 250 documents                                     | Souly et al.                             | experiment, up to 13 billion parameters            | 2025         |
| Tests of the monitoring of agents                 | METR, Redwood Research                   | outside tests with access granted by the companies | 2026         |

## Further reading

- RAND’s repository (RAND 2026, SL3 repository) is the most usable list of controls, because each has a text for weights.
- The draft of Security Level 5 (Thiergart et al. 2026) shows what changes if the attacker is a state.
- Greenblatt’s essay (Greenblatt 2024) presents the idea of a limit on traffic together with its doubts.
- The paper by Rinberg et al. (Rinberg et al. 2025) explains hidden messages in answers and how recomputation reveals them.
- The report of the Python Package Index (PyPI 2026, LiteLLM and Telnyx incident) is short and says exactly what users of packages can change.
- Google DeepMind’s strategy (Phuong et al. 2026) and the report by METR on Anthropic (Independent Assessment of Anthropic’s Agent Control and Moni) treat agents as possible insiders, one as a plan and one as a test.

## References

- Anthropic 2025, ASL-3 report. Activating AI Safety Level 3 Protections. https://assets.claude.com/807c59454757214bfd37592d6e048079cd7a7728.pdf
- Anthropic, December 2026 risk update. AI R&amp;D Risk Update: December 2026. https://assets.claude.com/5138206ba4bff1f425c849a6198b806a4d962ad5.pdf
- Asad and Grunseid 2026. Benchmarking Confidential Computing Performance on NVIDIA Blackwell GPUs. https://arxiv.org/abs/2608.26575
- Brown et al. 2026. Aggressive Compression Enables LLM Weight Theft. https://arxiv.org/abs/2601.01296
- DeepSeek 2025, inference system overview. deepseek-ai/open-infra-index: 202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md. https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md
- Frontier Governance Framework. Frontier Governance Framework. https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/microsoft/msc/documents/presentations/CSR/Frontier-Governance-Framework-Feb-2026.pdf
- Frontier Model Forum, foundational security brief. Issue Brief: Foundational Security Practices. https://www.frontiermodelforum.org/?p=2296
- Gemini 4 Argon Frontier Safety Framework Report. Gemini 4 Argon Frontier Safety Framework Report. https://storage.googleapis.com/deepmind-media/gemini/gemini_4_argon_fsf_report.pdf
- Google DeepMind 2026, FSF v3.1. Frontier Safety Framework. https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/strengthening-our-frontier-safety-framework/frontier-safety-framework_3-1.pdf
- GPT-6.3 Astra System Card. GPT-6.3 Astra System Card. https://deploymentsafety.openai.com/gpt-6-3-astra
- Greenblatt 2024. Preventing model exfiltration with upload limits. https://www.alignmentforum.org/posts/rf66R4YsrCHgWx9RG/preventing-model-exfiltration-with-upload-limits
- Hugging Face, safetensors README. huggingface/safetensors. https://github.com/huggingface/safetensors
- Independent Assessment of Anthropic’s Agent Control and Moni. Independent Assessment of Anthropic’s Agent Control and Monitoring Systems. https://metr.org/blog/2026-12-22-anthropic-control-assessment/
- Kellas et al. 2025. PickleBall: Secure Deserialization of Pickle-based Machine Learning Models (Extended Report). https://arxiv.org/abs/2508.15987
- Meta Superintelligence Scaling Framework. Meta Superintelligence Scaling Framework. https://research.meta.ai/static/meta-superintelligence-scaling-framework
- NIST SP 800-53 Rev. 5. NIST Special Publication 800-53 Revision 5. https://nvlpubs.nist.gov/nistpubs/specialpublications/NIST.SP.800-53r5.pdf
- NVIDIA, Secure AI whitepaper. NVIDIA Secure AI with Blackwell and Hopper GPUs. https://docs.nvidia.com/nvidia-secure-ai-with-blackwell-and-hopper-gpus-whitepaper.pdf
- OpenAI 2025, Preparedness Framework v2. Preparedness Framework. https://cdn.openai.com/pdf/18a02b5d-6b67-4cec-ab64-68cdfbddebcd/preparedness-framework-v2.pdf
- OpenAI, Frontier Governance Framework. . https://cdn.openai.com/pdf/e37d949b-8c9f-4d76-b99e-4272f4631a7e/openai-frontier-governance-framework.pdf
- Phuong et al. 2026. GDM AI Control Roadmap. https://arxiv.org/abs/2607.13087
- PyPI 2026, LiteLLM and Telnyx incident. Incident Report: LiteLLM/Telnyx supply-chain attacks, with guidance. https://blog.pypi.org/posts/2026-04-02-incident-report-litellm-telnyx-supply-chain-attack/
- PyTorch 2022, nightly dependency incident. Compromised PyTorch-nightly dependency chain between December 25th and December 30th, 2022.. https://pytorch.org/blog/compromised-nightly-dependency/
- RAND 2026, SL3 control data v1.5. RANDCorporation/achieving-AI-model-weight-sl3: sl3-controls-data.js. https://github.com/RANDCorporation/achieving-AI-model-weight-sl3/blob/main/sl3-controls-data.js
- RAND 2026, SL3 repository. RANDCorporation/achieving-AI-model-weight-sl3. https://github.com/RANDCorporation/achieving-AI-model-weight-sl3
- Responsible Scaling Policy. Responsible Scaling Policy. https://assets.claude.com/0bacdc8440ea96e62a8766d99ebe1d4eea6d5f3a.pdf
- Rinberg et al. 2025. Verifying LLM Inference to Detect Model Weight Exfiltration. https://arxiv.org/abs/2511.02620
- Rinberg et al. 2026 (Anthropic), FlashProve report. FlashProve: an open-source library for provable inference. https://www.anthropic.com/document/flashprove-technical-report
- Rinberg et al. 2026 (Anthropic), provable inference. Progress on provable inference for large language models. https://www.anthropic.com/research/provable-inference
- Risk Report: August 2026. Risk Report: August 2026. https://assets.claude.com/f61d49fa5596956a5dec75fea0e973bf6a6a8378.pdf
- SLSA v1.2, build track. Build: Track Basics. https://slsa.dev/spec/v1.2/build-track-basics
- SLSA v1.2, threats. Threats & mitigations. https://slsa.dev/spec/v1.2/threats
- Souly et al. 2025. Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples. https://arxiv.org/abs/2510.07192
- Stelling et al. 2025. Evaluating AI Providers' Frontier Safety Frameworks. https://arxiv.org/abs/2512.01166
- Thiergart et al. 2026. SL5 Standard for AI Security. https://arxiv.org/abs/2605.08449
- US Department of Justice, Ding verdict. Former Google Engineer Found Guilty of Economic Espionage and Theft of Confidential AI Technology. https://www.justice.gov/opa/pr/former-google-engineer-found-guilty-economic-espionage-and-theft-confidential-ai-technology
- xAI Frontier Artificial Intelligence Framework. xAI Frontier Artificial Intelligence Framework. https://media.x.ai/v1/website/xai-frontier-artificial-intelligence-framework-30-june-2026-f1f0c916.pdf
- Yin and Wang 2026. The Serialized Bridge: Understanding and Recovering LLM Serving Performance under Blackwell GPU Confidential Computing. https://arxiv.org/abs/2606.23969
- Zhu et al. 2024b. Confidential Computing on NVIDIA Hopper GPUs: A Performance Benchmark Study. https://arxiv.org/abs/2409.03992
