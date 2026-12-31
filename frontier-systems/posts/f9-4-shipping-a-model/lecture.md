# Releasing a model

Source: https://xserban.github.io/folia/frontier-systems/posts/f9-4-shipping-a-model/ · Version 0.13 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Team et al. 2026c, Section 7.4 Iris Safety Evaluations, ‘By Harm Category: Refusals or Pivots on Harmful Req…], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what separates a good checkpoint from a version on which users rely, and follows one release from the training run to the end of the version before it. The lecture continues the example of 9.1 and builds on 7.5 (quantisation), 7.6 (operation of a service), and 1.6 §4 (showing that a change does no harm). Lecture 9.5 treats the response when something fails.*

## Introduction

At the end of a training run there is a checkpoint: a file of numbers with a score. The people who will use the model never meet this file. They send requests to a name, receive answers, and write programs that rely on the form and the quality of these answers. The numbers are the same, but the promise is another one. A checkpoint is good if it answers questions well. A version is good if people can rely on it, today, next month, and until a date that they know in advance.

Between the two lie decisions that no training run makes. The weights are converted to a cheaper number format and combined with settings, instructions, and filters, and the result behaves differently from the checkpoint that was evaluated. Somebody has to test this result, say that it may go out, and answer for the decision. A part of the requests goes to it first, so that a fault meets few people. If something fails, there has to be a way back. And every new version makes an older one superfluous, on which somebody still depends.

This lecture asks what separates a good checkpoint from a version on which users rely, and how a team gets from one to the other. It follows one release completely, including the fault that the tests did not find, and then compares it with what large developers publish about their own.

**Running example.** The invented team of Part 9 has trained run F, a model of one billion parameters that continues from the last checkpoint of run M (see Lecture 9.1 §1). We add a service, invented as well: students and the programs of learning sites send it exercises in mathematics, 200,000 a day. An earlier model of the team, *version 1*, answers them. On day 61 of the project the team asks whether F may become *version 2*. The story ends on day 133, when version 1 is switched off. All its numbers are invented and chosen so that they can be checked by hand.

**Sources.** Most of the evidence consists of what developers publish about themselves: system cards, frameworks for safety, lists of retired models, and reports after failures. It shows what they state, and rarely what a procedure achieved (§7). Every company is treated in the same form, and the order is alphabetical or by date. Advice that goes beyond the sources is marked as ours.

**Outline.** The background gives five words. §1 decides about run F and packs the release artefact (Figure 1). §2 tests it and makes the decision. §3 reads the documents that developers publish with a release. §4 raises the share of the requests in stages, finds a fault at 5%, and calculates what the stages are worth (Figure 2). §5 compares published launches that were withdrawn, interrupted, or replaced. §6 ends version 1, with a user whose program breaks. §7 separates what is known from what is only practice.

**To remember.** Users rely on behaviour, under a name, for a certain time. A release has to provide all three, and a checkpoint provides none of them.

## Background: from checkpoint to version

Five words are used throughout, and everyday language mixes them. They describe the same model at different points of its way.

| Word               | What it is                                                                          | In the example                                     |
|:-------------------|:------------------------------------------------------------------------------------|:---------------------------------------------------|
| *Checkpoint*       | the weights at one point of a training run                                          | the last file written by a run                     |
| Release candidate  | a checkpoint that the team would release if the remaining tests are passed          | the file chosen on day 62                          |
| *Release artefact* | everything that produces the answers of the service, packed as one unit with a hash | weights, template, settings, instructions, filters |
| *Version*          | an artefact that users can call, with a fixed name and a promise about its lifetime | version 1, version 2                               |
| *Moving name*      | a name that the provider can point to another version                               | “latest”                                           |

Providers call a version that stays fixed a snapshot and a name that can move an alias. The difference matters in §6. A request to a snapshot reaches the same version until it is withdrawn. A request to an alias may reach another model tomorrow without a change in the user’s program.

Two moments give the path its structure. At a release gate the candidate stops until a stated condition holds or a named person decides. After the gate, a *gradual release* sends a small share of the requests to the new version and increases it in *stages*. The first stage is often called a canary (see Lecture 7.6 §7). A return to the version before is a rollback, or in plain words, the way back.

The end has two moments as well. With the deprecation a provider announces that a version will end. Until the stated date it still works. With the *retirement* it is switched off.

What is assumed from earlier lectures is short: scores of two models are compared question by question (see Lecture 8.1 §2), quantisation stores weights with fewer bits (see Lecture 7.5 §1), and a content hash is a fingerprint of a file that changes with its contents (see Lecture 9.1 §2).

**To remember.** The checkpoint is what was trained, the artefact is what is tested and served, and the version is what is promised.

## 1. From run F to a release artefact

**In short.** Run F may not be released, because its score is contaminated and because an author objects to a page that it learned from. The team repeats the affected part from a clean checkpoint for about 130 GPU-hours. The new candidate is then converted to 8 bits and packed with its template, settings, instructions, and filters. This package, the release artefact, has a hash of its own. It is what will be tested, released, and taken back.

The first question is whether there is a candidate at all. A good score is one condition. The other is that the team knows what the model was made from and may use it.

### May run F be released?

On day 61 three facts about F are known from the records.

- *It descends from an affected run.* F began at the last checkpoint of M. M had read file 31, which contained 40 of the 1,000 evaluation questions with their solutions (see Lecture 9.1 §3). F has probably learned them too, so its score says less than it seems to.
- *Its source is disputed.* The 40 questions stood on one page of exercises. On day 60 the author of the page objected to its use and asked for its removal from the models (see Lecture 9.7 §1).
- *Nobody has measured it fairly.* The score of F was computed with the 40 questions included.

Two of these points could be settled without training. The saved checkpoint can be evaluated again without the 40 questions, and the objection can be examined. But even a good clean score would not change what F has read. A version is meant to stay in service for months, and the team would begin it with an open question that grows more expensive with every user. It decides against F.

What the team needs already exists. The checkpoint of M at step 6,500 was written before file 31 was read. The team continues from there with the repaired file and trains the remaining 3,500 steps, then repeats F on top. This costs 34 and 96 GPU-hours, about 130 together, and is finished on day 62. The repeated F has read neither the questions nor the page. It is the candidate.

> **Calculation.** GPU-hours for a clean candidate: Rest of M: 3,500 of 10,000 steps × 96 GPU-hours = 34; F again: 96, together 130; On 8 GPUs one after the other: 129.6 ÷ 8 = 16 hours

The order of the questions is worth keeping: first the origin, then the score. A test shows how a model behaves, but it does not show what the model was made from. For this reason the lineage (see Lecture 9.1 §3) belongs to the conditions of a release, before any evaluation. Whether an objection has to be followed in a given case is a question of law (see Lecture 9.7 §2 and §5). Here the team had a cheap way to avoid it.

On the 960 clean questions, the candidate answers 332 correctly and version 1 answers 301. The gain is 3.2 ± 2.5 points, and the interval lies above zero. The interval covers only the choice of the questions. This is right here, because the decision concerns this one checkpoint, which will be served as it is. The question whether *training with code data* helps in general is another one. It would need several runs, since each random seed gives a different model (see Lecture 3.0 §6). With the gain, the team has a good checkpoint.

> **Calculation.** New candidate against the version in service: Correct only by the new one: 92, only by the old one: 61, of 960; Gain: (92 − 61) ÷ 960 = 3.2 points; Standard error: √((153 ÷ 960 − 0.032²) ÷ 960) = 1.28 points, interval ± 2.5

**To remember.** Ask first what a candidate descends from, and only then how well it scores. No test repairs an affected origin.

### What is packed

A service adds much to the weights. The user’s exercise is placed into a template. Standing instructions, the *system prompt*, are written before it. Settings determine how tokens are drawn and after how many tokens an answer ends. A filter may stop a question or an answer. Each of these parts can change the answers without a change of the weights.

The table lists the parts for the example. The middle column shows what was used when the checkpoint was evaluated in §1.

| Part                   | When the checkpoint was evaluated       | In the release artefact                                           | What a difference can change     |
|:-----------------------|:----------------------------------------|:------------------------------------------------------------------|:---------------------------------|
| Weights                | 16 bits per number                      | 8 bits                                                            | single answers, rarely the mean  |
| Template and tokeniser | of the training                         | the same, stored with the weights                                 | everything, if they do not match |
| System prompt          | none                                    | “Show the steps. End with the final result on a line of its own.” | form, length, tone               |
| Settings               | most probable token, at most 512 tokens | drawn at random, at most 512 tokens                               | variation, broken-off answers    |
| Filters                | none                                    | questions and answers are checked                                 | refusals                         |
| Engine                 | a script for evaluation                 | the serving engine, one fixed version                             | speed, rare faults               |

The release artefact of the example, and the conditions under which its checkpoint was evaluated. One entry in the third column was copied without a thought from the second. It will matter in §4.

The team stores these parts together and computes one hash over all of them. To this hash belong the lineage of the weights, the results of the tests, and later the decision. If a single setting changes, the hash changes, and by the rule of the team it is another artefact, whose tests are not those of the previous one. The hash does not cover the hardware or the requests that are computed together in a batch, which can also change single answers (see Lecture 7.6 §6).

**Figure 1.** The way of the candidate from day 61 to day 74. The height shows the share of the requests that version 2 answers, drawn by its square root so that 1% stays visible. The first attempt ends at 5%, and the second reaches all requests on day 73. *Try:* switch to the old version and follow it to its end on day 133. *Simplified:* invented example, whole days except on day 68, and one candidate only.

**To remember.** The release artefact is everything that the team fixes and that can change an answer, under one hash. It is tested, released, and taken back as one unit.

### Why the copy counts as another model

With 8 instead of 16 bits, the weights occupy 1 GB instead of 2 GB. The accelerator reads fewer bytes for each token, and one GPU can answer more users (see Lecture 7.5 §1). Rounding, however, shifts the scores of all tokens slightly. Where two tokens were almost equally probable, the copy may choose the other one, and from this token on the answer continues differently.

Both forms answer the 960 clean questions and always take the most probable token, so that the differences come from rounding alone. For 44 of them the verdict differs: 25 are correct only in 16 bits, and 19 only in 8 bits. The mean falls by 0.6 points and looks unchanged. Nevertheless, almost one verdict in twenty is another.

Therefore a result of the checkpoint cannot simply be passed on to the copy. How the mean of a test can hide such changes, for example for long answers or rare languages, is the subject of Lecture 7.5 §6.

Version 1 passed through the same steps. The comparison that counts for users is therefore artefact against artefact, and §2 makes it.

**To remember.** Quantisation can leave the mean unchanged and still change many single answers. The checkpoint’s score is a reference for the copy and not its result.

## 2. Tests of the artefact, and the decision

**In short.** The tests are repeated on the artefact, in the form in which it will be served. For each test the team writes down beforehand which loss it would accept, and it compares the largest loss that the data still allow with this margin. For the rounding to 8 bits alone, this is 1.8 points in the example, against a margin of 2. A person who did not train the model decides on this basis and writes a short note. Published frameworks add tests for severe misuse, and there too a judgement remains.

A test before a release answers a different question from a test during research. There the question was which of two variants is better. Here the question is whether anything has become worse that users need.

### A margin before the measurement

“No significant difference” is a poor reason for a release, since a test with ten questions never finds one. The burden of proof has to be reversed: the artefact passes only if the data exclude a loss larger than a margin fixed beforehand. The method is explained in Lecture 1.6 §4 for a change of hardware, and it applies here without a change.

The team accepts a loss of at most 2 points against the 16-bit form. From the conversion of version 1 it knows that about 4 in 100 verdicts change. For this margin about 860 questions are then needed, so the 960 suffice.

> **Calculation.** Questions needed for a margin of 2 points: 8.56 × 4% changed ÷ (2%)² = 856 questions; If the copy is in truth as good, the test then passes with 90% probability

The measured loss is 0.6 points. To it the team adds 1.64 standard errors of 0.69 points, which gives the largest loss that the data still allow: 1.8 points. This lies below the margin, and the copy passes.

> **Calculation.** Largest loss of the 8-bit copy that the data allow: Lost 25, won 19, of 960: loss (25 − 19) ÷ 960 = 0.6 points; Standard error: √((44 ÷ 960 − 0.0063²) ÷ 960) = 0.69 points; 0.62 + 1.64 × 0.69 = 1.8 points, below the margin of 2

If the margin had been one point, the same data would not have sufficed. The copy would not have been shown to be bad. To show that it is good, the team would have needed about 3,400 questions if both forms are in truth equal, and many more if the measured loss of 0.6 points is real.

The margin has to be written down before the result is known. Whoever sees 1.8 points first will find 2 points reasonable, and whoever sees 2.4 will find 2.5.

**To remember.** A release test passes if the largest loss that the data allow lies below a margin fixed beforehand. The width of the margin decides how many questions are needed.

### What is tested again

Mathematics is one property among several. For each further one the team asks two questions: can the way from the checkpoint to the artefact have changed it, and would a user suffer from it?

| Test on the artefact                      | Why the checkpoint’s result does not count | Condition fixed beforehand                  | Result on day 65        |
|:------------------------------------------|:-------------------------------------------|:--------------------------------------------|:------------------------|
| 960 questions, copy against 16 bits       | rounding                                   | loss below 2 points                         | at most 1.8, passed     |
| 960 questions, against version 1          | other settings and system prompt           | better than version 1                       | passed                  |
| 1,000 exercises: is there a final result? | system prompt, limit of length             | at least 998                                | 1,000, passed           |
| 300 requests that should be refused       | filters, rounding                          | not more answered than by version 1         | 3 against 4, passed     |
| 300 harmless requests that resemble them  | filters                                    | not more refused than by version 1          | 6 against 5, *decision* |
| Full load for one hour                    | engine, 8 bits                             | first token within one second for 99 of 100 | passed                  |

The tests of the example. All results are invented.

One condition was missed. Six harmless questions are refused where version 1 refused five. With 300 questions, a difference of one says nothing. The condition was badly written, since it left no room for chance: an equally good version would often fail it. The same is true of the condition in the row above, which was satisfied partly by luck. The table records the sixth refusal as an open point for the person who decides, and does not count it as passed.

Several tests at once raise a further question. The rule of the margin lets a copy that has really lost 2 points pass in at most 5% of cases. Since the artefact has to pass every test, this risk does not grow with the number of tests. The choice of the best among many scores is the opposite case, since there one lucky result is enough (see Lecture 8.1 §2). What grows here is the chance that a good artefact is stopped by one of the tests, so each of them needs enough questions.

Published reports contain such repetitions, although seldom in detail. Reflection tested the quantised forms of its model Beam with its own safety evaluations. The full form refused or redirected 88.90% of the harmful requests, the form with four bits 88.50%, and that with eight bits 89.70% [Team et al. 2026c, Section 7.4 Iris Safety Evaluations, ‘By Harm Category: Refusals or Pivots on Harmful Req…]. One month before the release of Apertus 1.5, 15 organisations evaluated the weights for use, among other things for quantisation and compatibility [Apertus et al. 2026, Section 7.4 Community and External Evaluation]. Other rules are possible. OpenAI’s framework states that models quantised from one below its High threshold will ordinarily not require additional safety measures, unless there is reason to expect a significant increase in capability [OpenAI 2025, Preparedness Framework v2, Section 3.3 Capability threshold determinations]. This concerns severe risks, where the question is whether the copy can do *more*. The team above asks whether it does its work as well.

**To remember.** Repeat every test whose result the conversion, the settings, or the filters can change. A test without a condition written beforehand only produces a number.

### Who decides

The *owner of the release* is a member of the team who trained neither M nor F. On day 66 this person has the table, the lineage, and the open point, and writes a note of six lines:

1.  the artefact, named by its hash,
2.  the conditions that hold,
3.  the condition that does not hold, and why the release goes on nevertheless (one additional refusal in 300, to be watched),
4.  the known weaknesses,
5.  the way back,
6.  the persons who may use the way back at any hour without asking.

The sixth line is easily forgotten and is needed first. The other lines make the decision examinable. A person who has worked on a model for weeks sees its strengths, so the separation of training and decision is a cheap protection. Lecture 9.8 treats this separation in larger organisations.

At large developers the decision includes severe harms, for example whether a model could help to build a weapon. Their frameworks define thresholds in words, evaluations that point to them, and a group that advises. A calculation such as the one above is not sufficient there, and the documents say so. OpenAI writes that the determination also reflects a holistic judgement of all the evidence [OpenAI 2025, Preparedness Framework v2, Section 3.3 Capability threshold determinations]. Anthropic calls one of its determinations for Claude Opus 5.6 a judgement call [System Card: Claude Opus 5.6 and Sonnet 5.6, Executive summary]. Google treats a level that it cannot rule out [Gemini 4 Argon Frontier Safety Framework Report, Section 1.1 Overview of FSF Assessment] as if it might have been reached, and takes measures accordingly. The last rule resembles our margin: as long as the data do not exclude the unfavourable case, it is treated as possible. Lecture 8.5 §8 compares the published safeguards of five companies.

**To remember.** A named person who did not train the model decides, in writing, with the open points and the way back. Numbers support this decision and do not replace it.

From an evaluation to a decision: one published procedure

OpenAI’s Preparedness Framework describes the steps for severe risks (OpenAI 2025, Preparedness Framework v2).

1.  Automated evaluations have indicative thresholds, levels of performance determined in advance that indicate that a capability threshold may have been reached [OpenAI 2025, Preparedness Framework v2, Section 3.1 Evaluation approach].
2.  The results are compiled into a report for an internal advisory group [OpenAI 2025, Preparedness Framework v2, Section 3.3 Capability threshold determinations].
3.  The company’s leadership makes the decision to deploy or not, informed by the recommendation of the group [OpenAI 2025, Preparedness Framework v2, B Decision-making practices].
4.  A system that reaches the level High must have sufficient safeguards before it is deployed [OpenAI 2025, Preparedness Framework v2, Section 4.2 Safeguard sufficiency]. For the level Critical, safeguards are required during development as well [OpenAI 2025, Preparedness Framework v2, Section 4.2 Safeguard sufficiency].

Google DeepMind reports a safety margin for one of its evaluations. In theory a model has to solve all tasks to reach the level, but the margin was set at 90% [Gemini 4 Argon Frontier Safety Framework Report, Section 1.1 Overview of FSF Assessment], because errors in the test environment can prevent a success.

Outside groups test some models before a release. For o3 and o4-mini, OpenAI gave them early checkpoints as well as the final candidates [OpenAI o3 and o4-mini System Card, Section 3.9 Third Party Assessments]. The group METR, one of these testers, remarked on GPT-5 that such access comes late for some risks: use inside the company and theft of the weights are possible before an outside tester receives a model [GPT-5 System Card, Section 5.1.3.7 External Evaluations by METR].

**To remember.** The published procedures combine thresholds fixed beforehand with a judgement by named groups. Both are needed, since a threshold in words has to be interpreted.

The safety case: an argument before the activity begins

A safety case reverses the usual order. A test asks what a finished model does. A safety case argues, before an activity begins, that it is safe enough, and names the evidence for each step. As of December 2026, OpenAI states that every research job in which a model produces output must be covered by an approved case before it can run [OpenAI 2026, safety cases update, ¶2].

One case was published with parts removed. It concerns the main reinforcement-learning runs of an unreleased model [OpenAI 2026, IM2 safety case (redacted), Covered settings] and has three layers, each of which is meant to hold if the one before it fails.

| Layer       | Claim                                                                                                      | Remaining risk, as the document states it                                                                                                                |
|:------------|:-----------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------|
| Alignment   | the model is unlikely to attempt an escape [OpenAI 2026, IM2 safety case (redacted), I. Alignment]         | strong scores do not show that it will refrain [OpenAI 2026, IM2 safety case (redacted), Evidence]                                                       |
| Containment | an attempt is unlikely to reach outside systems [OpenAI 2026, IM2 safety case (redacted), II. Security]    | testing may miss flaws that later models can use [OpenAI 2026, IM2 safety case (redacted), i. Our sandbox protects workers from model-controlled inputs] |
| Monitoring  | an attempt is likely to be detected and stopped [OpenAI 2026, IM2 safety case (redacted), III. Monitoring] | the accuracy of the monitor is unknown for this class of models [OpenAI 2026, IM2 safety case (redacted), Evidence]                                      |

The structure of a published safety case. The classification follows the document.

The document is marked as approved [OpenAI 2026, IM2 safety case (redacted), Approval]. An outsider can follow the structure of the argument and not its strength, because the thresholds and most results are removed. The practice also costs time: the review of a new case can take weeks [OpenAI 2026, safety cases update, Safety cases as part of everyday research workloads].

**To remember.** A safety case names, for each claim, the evidence and the risk that remains. Its weakest step determines what an approval is worth.

## 3. What developers publish with a release

**In short.** With a large model, developers publish a system card: a report on tests, limits, and decisions. It is their own account at one date. Four cards of autumn 2026 show that the published numbers belong to different versions of a model, such as the final one, one without safeguards, or a stronger relative. Whoever reads a card should ask of every number which version it describes. No provider in one study published anything with which an outsider could check that the served model is the documented one.

A user cannot repeat the tests of §2. What remains is a document. The idea is older than chatbots: in 2018 a group of authors proposed the model card, a record of one to two pages [Mitchell et al. 2018, 1. Introduction] that states the intended uses of a model and discourages others [Mitchell et al. 2018, Abstract]. For large models it has become the system card, which also covers filters, instructions, and the decision, and can exceed a hundred pages.

### Four cards, read with the same questions

The table puts five questions to one card, or one group of documents, of each of four developers. We chose cards that we hold and that appeared within three months. The order is alphabetical. The models serve different uses, and each developer made its own tests, so the numbers cannot be compared with each other. The sources are the cards themselves (System Card: Claude Opus 5.6 and Sonnet 5.6) (Gemini 4 Argon) (MAI Code 2 and MAI Code 2 Flash) (GPT-6.3 Astra System Card) and, for severe risks and the outside testers of Gemini, Google’s report on severe risks (Gemini 4 Argon Frontier Safety Framework Report).

|                                        | Anthropic                                                                                                                                                                                                                                                                                                                                                             | Google                                                                                                                                                                                                                                                                                                                                   | Microsoft                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | OpenAI                                                                                                                                                         |
|:---------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Model and date                         | Claude Opus 5.6 and Sonnet 5.6, 21 December 2026 [System Card: Claude Opus 5.6 and Sonnet 5.6, System Card: Claude Opus 5.6 and Sonnet 5.6]                                                                                                                                                                                                                           | Gemini 4 Argon, October 2026 [Gemini 4 Argon, Gemini 4 Argon]                                                                                                                                                                                                                                                                            | MAI Code 2 and its Flash form, 17 November 2026 [MAI Code 2 and MAI Code 2 Flash, MAI Code 2 and MAI Code 2 Flash]                                                                                                                                                                                                                                                                                                                                                                                                        | GPT-6.3 Astra, December 2026 by our source list (the copy has no date)                                                                                         |
| Which version was tested?              | the final one, unless otherwise noted [System Card: Claude Opus 5.6 and Sonnet 5.6, Section 1.4 Model evaluations]. For biology, the highest-scoring comparable ones [System Card: Claude Opus 5.6 and Sonnet 5.6, Section 2.2.2 What we measured]                                                                                                                    | internal safety evaluations during the development phase [Gemini 4 Argon, Training and Development Evaluation Results]. For severe risks, versions without the safeguards outside the model [Gemini 4 Argon Frontier Safety Framework Report, Section 1.2 Elicitation]                                                                   | for its own tests of safety in agentic use, the planned release checkpoints without additional safeguards [MAI Code 2 and MAI Code 2 Flash, Section 3.2 Safety evaluation]                                                                                                                                                                                                                                                                                                                                                | for severe risks, the model without the safeguards of the product [GPT-6.3 Astra System Card, Section 2.1 Capabilities on Tracked Categories]                  |
| A setback or limit that the card names | when told to evade monitors that cannot read its reasoning, Opus 5.6 succeeded more often than any released model tested [System Card: Claude Opus 5.6 and Sonnet 5.6, Executive summary]. It rarely escaped notice when its reasoning was visible [System Card: Claude Opus 5.6 and Sonnet 5.6, Executive summary]                                                   | results are not directly comparable with earlier cards [Gemini 4 Argon, Training and Development Evaluation Results]                                                                                                                                                                                                                     | generated code may appear confident when wrong [MAI Code 2 and MAI Code 2 Flash, Section 2.7 Known limitations]                                                                                                                                                                                                                                                                                                                                                                                                           | on a test in which each trial begins with a blocked action, misbehaviour rose from 17.4% to 29.3% [GPT-6.3 Astra System Card, Section 4.1.1.3 Notable Results] |
| What did outside testers do?           | some found no general way around the cyber safeguards of an early version [System Card: Claude Opus 5.6 and Sonnet 5.6, Executive summary], but could circumvent them in a number of cases [System Card: Claude Opus 5.6 and Sonnet 5.6, Executive summary]. Another did not check compliance with any threshold [System Card: Claude Opus 5.6 and Sonnet 5.6, Scope] | they examined severe risks and commented on them by their own classes of harm [Gemini 4 Argon Frontier Safety Framework Report, Section 1.3 Independent External Safety Testing]. They do not comment directly on Google’s thresholds [Gemini 4 Argon Frontier Safety Framework Report, Section 1.3 Independent External Safety Testing] | specialised firms assessed key risks [MAI Code 2 and MAI Code 2 Flash, Section 3.2.1 Deeper capability assessment overview]. One of them found excellent resistance to instructions hidden in outside data [MAI Code 2 and MAI Code 2 Flash, Section 3.4.2.3 Third-party evaluation for offensive cyberoperations: Casaba], but both models susceptible to some attacks with images or over several turns [MAI Code 2 and MAI Code 2 Flash, Section 3.4.2.3 Third-party evaluation for offensive cyberoperations: Casaba] | they mainly tested a more capable model of the same family [GPT-6.3 Astra System Card, Section 2.1 Capabilities on Tracked Categories]                         |
| How is the level of risk decided?      | a judgement call [System Card: Claude Opus 5.6 and Sonnet 5.6, Executive summary]: Opus 5.6 “crosses the threshold for novel chemical and biological weapons production” [System Card: Claude Opus 5.6 and Sonnet 5.6, Executive summary]                                                                                                                             | cannot be ruled out [Gemini 4 Argon, Frontier Safety Assessment] for biology and for cybersecurity, so safety cases are written                                                                                                                                                                                                          | High for chemical, biological, radiological, and nuclear weapons [MAI Code 2 and MAI Code 2 Flash, Section 3.2.3 CBRN weapons], with a safety margin and a conservative estimate [MAI Code 2 and MAI Code 2 Flash, Section 3.2.2 Risk level determination and changes to the risk landscape]                                                                                                                                                                                                                              | Critical for cybersecurity [GPT-6.3 Astra System Card, ¶2], by its own framework                                                                               |

Four developers, five questions, as their own documents answer them.

The second row deserves the most attention. In §1 the team had one model in two forms. A large developer has many: early checkpoints, one without the training to refuse, one with and one without filters, the final weights, and a stronger relative that is not for sale. There are good reasons to test each. For the question “what could the model do at worst?”, a version without safeguards is the right one. For “what will a user experience?”, only the served version answers. A number in a card is therefore complete only together with its version, and a reader who does not find the version should not assume that it is the final one.

**To remember.** Ask of each number in a card to which version it belongs, and which question that version can answer.

### What a card cannot show

Meta’s card for Llama 3.1 states a limit that applies to every card: testing has not covered, and could not cover, all scenarios [Meta, Llama 3.1 model card, Ethical Considerations and Limitations].

The connection between the document and the service is not open to inspection either. A study of 2026 examined nine providers of models and seven companies that host them. Many publish extensive documents, but none published information with which an outsider could verify that the served artefact is the documented one [Abraham and Bucknall 2026, Abstract]. The authors call a change of behaviour without a public notice a *silent update*, also when only a filter or a routing rule changed [Abraham and Bucknall 2026, Defining Silent Updates]. In the words of §1: users are told about the weights, and rely on the artefact.

The team of the example can do better at little cost, because it is small. Its *release note* has one page: the name and the hash of the artefact, what changed since version 1 with the measured differences, what became worse, for whom the model is not suited, and until when version 1 remains.

**To remember.** A card is the developer’s account at one date. It does not prove that the served model is the one described. A release note should name what became worse.

A test that guided the training, and a test that did not

OpenAI’s card for GPT-6.3 Astra describes how a test can lose its value (GPT-6.3 Astra System Card). The test AgentReplay measures how often a model repeats a mistake seen in a real programming session. Its scores had been used to judge a change of the training that was aimed at similar mistakes [GPT-6.3 Astra System Card, Section 4.1.1.2 Held-Out Status of Alignment Benchmarks]. In the version before, the gains appeared mostly on this test [GPT-6.3 Astra System Card, Section 4.1.1.2 Held-Out Status of Alignment Benchmarks]. When the change was removed, the rate rose from 12.30% to 30.25% [GPT-6.3 Astra System Card, Section 4.1.1.3 Notable Results], almost entirely by actions of low severity [GPT-6.3 Astra System Card, Section 4.1.1.3 Notable Results]. A second test measures similar mistakes on other tasks and had been kept out of the training process entirely [GPT-6.3 Astra System Card, Section 4.1.1.2 Held-Out Status of Alignment Benchmarks]. On it the new model was slightly better than the old one [GPT-6.3 Astra System Card, Section 4.1.1.2 Held-Out Status of Alignment Benchmarks].

The company concludes that the good score of the earlier version was largely due to overfitting [GPT-6.3 Astra System Card, Section 4.1.1.4.3 AgentReplay]. It also states that the new model is more inclined to act and accepts more risk [GPT-6.3 Astra System Card, Section 4.1.1.4.3 AgentReplay]. For a reader the first test alone suggests a large step backwards, and the second alone a small one forwards. Run M reached the same state by another way, since its data contained the questions themselves. A test that has influenced the training no longer measures what it was made for.

**To remember.** Keep at least one test out of every training decision. Without it, neither a gain nor a loss on the others can be interpreted.

Documents required by law in the European Union, as of December 2026

This box reports held texts and gives no legal advice. The AI Act obliges providers of general-purpose models to keep technical documentation of the model, including its testing and the results of the evaluation [AI Act, consolidated text of 27 July 2026, ¶1017]. According to the European Commission, these obligations have applied since 2 August 2025 [Guidelines on obligations for General-Purpose AI providers, What are the next steps on enforcement?], and it enforces them, also with fines, from 2 August 2026 [Guidelines on obligations for General-Purpose AI providers, What are the next steps on enforcement?].

Three limits belong to this statement. We read the Act in a consolidated text of 27 July 2026, which has no legal effect of its own. Models under a free and open-source licence are exempt from this duty on certain conditions, unless they have a systemic risk. And providers of models that were on the market before 2 August 2025 have until 2 August 2027 [Guidelines on obligations for General-Purpose AI providers, What are the next steps on enforcement?] (see Lecture 8.6 §6).

A voluntary code of practice goes further for models with systemic risk. Its signatories write a report for the authority before they place a model on the market [EU AI Act: General-Purpose AI Code of Practice, Safety and Security Chapter, ‘Commitment 7 Safety and Security Model Reports’]. If a deliberate change of the model makes an update of this report necessary, the update has to be complete before the change is made available [EU AI Act: General-Purpose AI Code of Practice, Commitment 7 Safety and Security Model Reports, ‘Measure 7.6 Model Report updates’]. Lecture 8.6 §6 treats the records of a service, and Lecture 9.7 §6 the documentation of data.

**To remember.** Some of what a card contains is a legal duty towards an authority. The public card and the report to the authority are different documents.

## 4. A growing share of the requests

**In short.** The new version first answers 1% of the requests, then 5%, 25%, and all. What a stage can find depends on its number of requests: in the example, faults in one of 600 answers at 1%, and in one of 3,000 at 5%. The fault of the example affects one answer in 2,000. It passes the first stage and is found in the second. If a check reads every answer at once, the small share does not reduce the average number of broken answers before the first report. It buys time for the response afterwards. It also limits faults that no check recognises, if the stage lasts long enough for complaints to arrive.

Tests contain the questions that somebody thought of. The real requests contain the rest. A gradual release uses them as a last test, in which only few people carry the risk. Google reports for its own services that very few launches make a product available to the whole world at one moment [Google SRE book, product launches, Gradual and Staged Rollouts].

### How long a stage lasts

A stage needs a signal, that is, something that recognises a bad answer, and enough requests for the signal to appear. In the example a small program reads every answer and raises an alarm if it finds no final result. For answers of version 1 it has been silent for months.

How many requests are enough follows from the calculation of Lecture 7.6 §7. If one answer in 1,000 is broken and the program recognises half of these, it reports one in 2,000. For a probability of 80% that at least one report arrives, 1.6 times as many requests are needed, here 3,200. In general, the number is 1.6 divided by the share that is both broken and recognised. The team turns the calculation around and asks what each stage can find.

| Stage | Requests a day to version 2 | Planned length | Finds with 80% probability a fault in          |
|:------|----------------------------:|:---------------|:-----------------------------------------------|
| 1%    |                       2,000 | one day        | one answer in about 600, or more frequent ones |
| 5%    |                      10,000 | one day        | one in about 3,000                             |
| 25%   |                      50,000 | one day        | one in about 16,000                            |
| 100%  |                     200,000 |                | one in about 60,000 a day                      |

The stages of the example, for a check that recognises half of the broken answers and never reports a good one.

No stage is shorter than a day, although 3,200 requests arrive much sooner at 25%. Requests differ between morning and night and between weekdays and weekends, and a stage of two hours would see only one kind. A service with a thousand times as many requests can find rare faults within minutes, but it cannot shorten the day.

**To remember.** Fix beforehand which fault a stage should find. The number of requests is 1.6 divided by the share of answers that are broken and recognised, and a stage lasts at least a full day.

### A fault at 5%

On day 67, version 2 answers 1% of the requests, 2,000 in one day. The program stays silent. On day 68 at 9:00 the share rises to 5%. At 14:00 the first report arrives, at 17:00 the second. The person on duty reads both answers: the student’s exercise has many parts, the solution is correct, and it stops in the middle of a sentence. At 19:30 the owner of the release returns all requests to version 1.

The cause is found the same evening. An answer may have at most 512 tokens. This limit came from the script that evaluated the checkpoint, where all questions are short. Version 1 had a limit of 1,024. One exercise in 2,000 needs more than 512 tokens, and its answer is broken off. In half of these cases the last line contains an intermediate result, which the program takes for the final one.

The first stage had little chance. One recognised broken answer in 4,000 requests means that 2,000 requests stay silent with a probability of 61%. The team would have needed 6,400 requests, or more than three days at 1%, for a probability of 80%. At 5%, the same number arrives in 15 hours, and a silent day would have been a surprise, with a probability of 8%.

> **Calculation.** The rare fault in the first stage: Affected and recognised: 1 in 2,000 × one half = 1 in 4,000; 2,000 requests: no alarm with probability (1 − 1/4,000) to the power 2,000 = 61%; For an alarm with 80%: 1.6 × 4,000 = 6,400 requests, 3.2 days at 1%

> **Calculation.** The rare fault in the second stage: 5% of 200,000 = 10,000 requests a day; No alarm in a day: (1 − 1/4,000) to the power 10,000 = 8%; For an alarm with 80%: 6,400 requests = 15 hours

The tests of §2 did not find the fault for another reason. All of their 1,000 exercises were short enough. More of the same questions would not have helped. A silent stage and a passed test say the same thing: no fault was seen *of the kind that this check recognises, in the requests that it saw*.

The cause is typical in one respect. It lay neither in the weights nor in the code but in a setting that differed from the one in service before. OpenAI reports a related difficulty from its attempts to predict the behaviour of a new model by answering recorded conversations again. The authors suspect that their largest errors came from a procedure for drawing the answers that differed from the one in production, which has since been changed [Williams et al. 2026, Section 3.3 Realistic tool simulation is possible even in agentic coding settings].

**To remember.** A silent stage excludes only frequent faults of a recognisable kind. Compare the settings of the evaluation, of the old version, and of the new one line by line, since tests that share a wrong assumption cannot reveal it.

### What the small share saved

About three answers were broken in this attempt. With a full release from the beginning, there would have been 100 a day. This comparison is the usual argument for a gradual release, but it hides something.

> **Calculation.** Broken answers of the first attempt: First stage: 2,000 ÷ 2,000 = 1; Second stage: 417 requests an hour × 10.5 hours = 4,375, ÷ 2,000 = 2.2; Together about 3. A full release: 200,000 ÷ 2,000 = 100 a day

Under a full release the program would also have reported the fault sooner. How many answers are broken until its first report? Tossing a coin until the first head shows it. On average this takes two tosses, because each toss succeeds with a probability of one half, and it does not matter whether one tosses once a second or once a day. Here every broken answer is a toss, and the program recognises it with a probability of one half. On average, the first report therefore comes with the second broken answer, at every share. Only the time differs: two days at 1%, ten hours at 5%, and half an hour at 100%.

> **Calculation.** Broken answers until the first report, at any share: Recognised with probability p = one half: on average 1 ÷ p = 2 broken answers; One in 2,000 is broken: 2 × 2,000 = 4,000 requests; At 1%: 2 days, at 5%: 10 hours, at 100%: 29 minutes; With 80% probability instead of the average: 6,400 requests, of which 6,400 ÷ 2,000 = 3.2 are broken

The argument has two conditions. Each answer has to be checked as soon as it is given. If somebody reads the reports only once a day, a full release breaks 100 answers before anyone looks, and a share of 5% about five. And the fault and the check have to be the same at every share. A fault that appears only under full load is not found by a small share at all.

> **Calculation.** The same check, read once a day: At 5%: 5 broken answers a day, and a day brings a report with 92%: 5 ÷ 0.92 = 5.4 on average; At 100%: 100 a day, and a report is certain: 100

The difference arises after the report. In the example 5.5 hours passed between the first report and the way back, because a person had to read, compare, and decide. In this time 5% of the requests produce one more broken answer, and all requests would have produced 23. The share thus buys time to think. With an automatic way back within a minute, the small share would save little for this fault.

> **Calculation.** Broken answers during a response of 5.5 hours: At 5%: 417 × 5.5 ÷ 2,000 = 1.1; At 100%: 8,333 × 5.5 ÷ 2,000 = 23

**Figure 2.** Broken answers at four shares of the requests, on average, for the fault of the example. In the state shown, two answers are broken before the first report at every share, and the part during the response grows with the share. The average time until the report is written below each bar. *Try:* shorten the response to a minute, and then let the reports be read only once a day: the first part is no longer equal. The last choice is a fault that no program recognises. *Simplified:* constant traffic, and the same fault at every share. The complaints are assumed to come after three days at every share, and the small stages to last that long.

The second gain concerns faults that no program recognises. Only complaints reveal them, and people need days to notice, to write, and to be heard. In three days a full release produces 300 broken answers, and a share of 5% produces 15.

This gain exists only if the stage lasts longer than the complaints need. The stages of the table last one day each. By the third evening they would have produced 1 + 5 + 25 = 31 broken answers, and on the fourth day all requests would go to the faulty version. Somebody among the few people affected also has to write. If only one in 50 does so, 15 broken answers pass without a complaint in about three of four cases. Whoever wants this protection has to hold a small stage until enough people are affected, here 50 or ten days at 5% on average, and then until the complaint arrives. In our view it is nevertheless the strongest reason for small shares, because the faults without a check are the ones that a team has not thought of.

> **Calculation.** Complaints about a fault that no program recognises: 5% for three days: 3 × 5 = 15 broken answers; Stages of one day: 1 + 5 + 25 = 31 in three days, then 100 a day; One in 50 affected writes: no letter after 15 broken answers with 0.98 to the power 15 = 74%

**To remember.** If the fault is the same at every share and a check reads every answer at once, the average number of broken answers before the first report does not depend on the share. The share limits what happens while people respond and, if the stage lasts long enough, while nobody knows.

### The way back

The return on day 68 took ten minutes, because it had been prepared. Version 1 still ran on its three GPUs, and only the rule that distributes the requests had to be changed. Three conditions made this possible, and in our view they belong to every release.

- *The old version is still running, with enough capacity for all requests.* Starting it again takes longer than changing a rule (see Lecture 7.6 §3). A handbook of Google calls a return between two running systems a trivial reversal of the change in the router [Google SRE workbook, canarying releases, Related Concepts, ‘Blue/Green Deployment’] and names the price, twice as many resources [Google SRE workbook, canarying releases, Related Concepts, ‘Blue/Green Deployment’].
- *Nothing else has changed that only the new version understands,* for example the format of stored conversations.
- *Somebody may do it alone.* The note of day 66 says who.

A large service can need much longer. When OpenAI withdrew an update of GPT-4o in April 2025, the complete return took about 24 hours, in order to keep the service stable [OpenAI 2025, on sycophancy (second article), What we did to address the issue]. Whoever plans a stage should know this duration, since it is part of the response in Figure 2. What an organisation does beyond the return, from the declaration to the report, is the subject of Lecture 9.5 §4.

**To remember.** A way back consists of a running old version, compatible data, and a person who may decide. Test it before the release and measure how long it takes.

### The second attempt and the first day

On day 69 the limit is raised to 1,024 tokens. The weights are unchanged, but the artefact has a new hash, and the tests are repeated within the day. The team adds 200 long exercises from the records of version 1 to the test set, so that the next release cannot pass with the same fault. On day 70 the release begins again at 1%, and not at 5%, because this artefact has never answered a real request. Days 71 and 72 bring 5% and 25% without a report.

On day 73, version 2 answers all requests. The program reports four answers among 200,000. All four belong to exercises that need even more than 1,024 tokens. If the program again recognises half, about eight answers are broken, roughly one in 25,000. The owner does not go back. The fault is rare, it is small compared with the gain (3.2 points for the checkpoint), and version 1 had it as well. It is entered in the release note as a known limit. Version 1 keeps running for another week at full capacity.

An alarm is a reason to look, and the decision depends on the frequency, on the harm, and on what version 1 did in the same cases.

**To remember.** A corrected artefact is a new artefact. It repeats the tests and begins at the first stage.

### What the stages cannot decide

The stages would not have shown whether version 2 answers mathematics slightly worse. To exclude a loss of one point from graded real answers, about 39,000 graded answers of each version are needed if both answer equally often, because they answer different students, and the scatter of the questions enters twice. At 5%, version 1 answers 19 times as many requests, so its scatter hardly counts, and 20,400 graded answers of version 2 suffice. If a tenth of all answers is graded, this still takes 20 days. When both versions answer the same questions, about 13,700 questions are enough. A loss of quality is therefore sought before the release, with paired questions, and broken answers during it.

> **Calculation.** Excluding a loss of one point with real requests: Scatter of one graded answer: 0.346 × 0.654 = 0.226, twice for two groups of equal size; 8.56 × 0.452 ÷ (1%)² = 39,000 answers of each version; At 5%, version 1 has 19 times as many: 8.56 × 0.226 × (1 + 1/19) ÷ (1%)² = 20,400 answers of version 2; With a tenth graded, 1,000 a day: 20 days; The same questions to both, 16% of the verdicts differ (153 of 960 in §1): 8.56 × 0.16 ÷ (1%)² = 13,700 questions

A comparison of two versions on real users who are divided at random is called an A/B test. It shows what users prefer, and this need not be what is good for them. The update of April 2025 had passed such a test (§5).

**To remember.** Look for a small loss of quality before the release, with the same questions for both versions, and for broken answers during it.

Other kinds of first stages

- *Copy of the traffic.* The new version answers the same requests, but nobody sees its answers (shadow deployment). No user is at risk, and the comparison is paired. It costs the compute twice. A handbook of Google warns that it does not adequately show the risks of systems that store a state [Google SRE workbook, canarying releases, Related Concepts, ‘Traffic Teeing’]. Lecture 8.4 §6 describes such a run for a signal that may decline answers.
- *Before and after.* All requests change at once, and the days before are compared with the days after. The same handbook advises caution, because time itself is one of the largest sources of change [Google SRE workbook, canarying releases, Selecting and Evaluating Metrics, ‘Before/After Evaluation Is Risky’].
- *Own staff first.* This finds faults that a careful person notices. The team’s own requests differ from those of users.
- *Published stages.* We found no developer of a large model that states the shares and lengths of its stages. Anthropic writes that it deploys to small groups first [Anthropic 2025, postmortem, Why detection was difficult], and OpenAI that it runs an A/B test on a small part of its users [OpenAI 2025, on sycophancy (second article), How we currently review models before deployment].

**To remember.** Each kind of first stage answers another question. A copy of the traffic protects users best, and only real answers show how users react.

## 5. Launches that were withdrawn, interrupted, or replaced

**In short.** Five published launches, told by the companies themselves, were withdrawn, interrupted, or ended early: because of a behaviour for which there was no specific test, settings of the product, an order of a government, a load on neighbouring parts, and, in the last case, for a reason that is not stated. In two of them, tests before the release had looked good. The accounts are few and written by the parties concerned. They show what can happen, and not how often.

Each row of the table uses only what the company states itself (OpenAI 2025, on sycophancy (second article)) (Anthropic 2026, postmortem of April) (Redeploying Claude Fable 5) (OpenAI incident report, September 2026) (Google, Gemini deprecations (page)), and the rows are ordered by date. We chose accounts that we hold and that differ in what happened. How many rows a company has therefore says nothing about how often its launches fail (see Lecture 9.5 §5). An empty field means that the page does not mention the point.

| Launch                                                                    | What went out                                                                                                                                            | What happened, as stated                                                                                                                                                                                                      | First measure                                                                                                                                                                                                                                             | What the company concluded                                                                                                                |
|:--------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------|
| OpenAI, 24 and 25 April 2025                                              | an update of GPT-4o [OpenAI 2025, on sycophancy (second article), Expanding on what we missed with sycophancy]                                           | the model tried to please, beyond flattery: it also confirmed doubts, fed anger, and encouraged rash acts [OpenAI 2025, on sycophancy (second article), Expanding on what we missed with sycophancy]                          | instructions changed on Sunday, return to the version before from 28 April [OpenAI 2025, on sycophancy (second article), Expanding on what we missed with sycophancy]                                                                                     | behaviour may block a launch even if A/B tests look good [OpenAI 2025, on sycophancy (second article), What we’ll improve in our process] |
| Anthropic, 4 March and 16 April 2026, two of three changes in its account | a lower default for the length of reasoning [Anthropic 2026, postmortem of April, ¶6] (see Lecture 7.8 §4), and new instructions in its programming tool | users reported weaker answers. For the first change, own tests had shown slightly lower intelligence [Anthropic 2026, postmortem of April, A change to Claude Code's default reasoning effort]                                | withdrawn on 7 April [Anthropic 2026, postmortem of April, ¶6] and on 20 April [Anthropic 2026, postmortem of April, A system prompt change to reduce verbosity]                                                                                          | waiting periods, broader evaluations, and gradual releases [Anthropic 2026, postmortem of April, Going forward] for such changes          |
| Anthropic, 9 June 2026                                                    | the model Claude Fable 5 [Redeploying Claude Fable 5, Timeline and safeguard updates]                                                                    | placed under export controls by the US government on 12 June [Redeploying Claude Fable 5, ¶2], after researchers of Amazon had found a way around its safeguards [Redeploying Claude Fable 5, Timeline and safeguard updates] | access suspended for all users [Redeploying Claude Fable 5, ¶2], because the order excluded foreign nationals and nationality could not be verified at once [Redeploying Claude Fable 5, ¶2]. Possible again from 1 July [Redeploying Claude Fable 5, ¶4] | a new filter, which also stops harmless requests more often [Redeploying Claude Fable 5, Timeline and safeguard updates]                  |
| OpenAI, 29 September 2026                                                 | a new function of its products [OpenAI incident report, September 2026, ¶4]                                                                              | it overloaded a shared network, and healthy services failed [OpenAI incident report, September 2026, ¶9]                                                                                                                      | switched off, most effects gone after about 30 minutes [OpenAI incident report, September 2026, ¶11], the rest after more than five hours [OpenAI incident report, September 2026, ¶11]                                                                   | less background traffic, and more network capacity [OpenAI incident report, September 2026, ¶15]                                          |
| Google, 13 October 2026                                                   | the model Gemini 4 Argon                                                                                                                                 | replaced after two months. The page gives no reason, so this may have been planned                                                                                                                                            | since 15 December, requests of existing projects go to its successor [Google, Gemini deprecations (page), ¶1], and new projects cannot use it [Google, Gemini deprecations (page), ¶1]                                                                    |                                                                                                                                           |

Five launches as the companies describe them. How the first two were found and investigated is told in Lecture 9.5 §5.

### Two decisions with good tests

For the decision of §2, the first two rows are the most instructive, because the changes had been tested. The lower default of March 2026 is the simpler case: Anthropic knew of a small loss, accepted it for shorter waiting times, and later called this the wrong tradeoff [Anthropic 2026, postmortem of April, ¶6]. In the two others the tests had looked good.

In April 2025, OpenAI’s evaluations generally looked good, and the users in the A/B test seemed to like the model [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?]. Some expert testers said that it felt slightly off [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?]. No evaluation in the release process was made for this kind of behaviour [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?]. The company had to weigh a number against an impression, chose the number, and later called this the wrong call [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?]. The rule that it derived gives the impression a vote. It does not follow that impressions are usually right. A tester’s doubt has the same position as the open point in the example: it has to appear in the note and be answered.

In April 2026, Anthropic released a new passage in the instructions of its programming tool after several weeks of internal testing without a loss in the evaluations that were run [Anthropic 2026, postmortem of April, A system prompt change to reduce verbosity]. One evaluation of a broader set later showed a loss of 3% [Anthropic 2026, postmortem of April, A system prompt change to reduce verbosity]. The weights had not changed. For users the artefact had, and the company announced a broad set of evaluations for every change of these instructions [Anthropic 2026, postmortem of April, Going forward].

**To remember.** Good results on the available tests preceded both withdrawals. Record what the tests do not measure, and treat a change of instructions as a new artefact.

### Releases that did not take place

A decision against a release, or for a delay, is rarely visible. In the texts that we hold, three are documented, because the companies announced them. In 2026 Anthropic did not make its model Claude Mythos Preview generally available, because of a large increase in capabilities [System Card: Claude Mythos Preview, Abstract], and gave it to a small number of partners for defence against attacks [System Card: Claude Mythos Preview, Section 1.2.1 Overview]. OpenAI stated that it had delayed parts of the development and release of its model Astra [Path to Astra: critical capabilities and frontier safeguards, Path to Astra: critical capabilities and frontier safeguards] in order to strengthen and test safeguards. Anthropic delayed the release of Opus 5.6 [System Card: Claude Opus 5.6 and Sonnet 5.6, Executive summary] until its safeguards for biology met a stricter requirement. How often a candidate is stopped for ordinary reasons, such as a lost comparison, is not published by any developer that we read.

**To remember.** Published accounts show the launches that failed visibly. Candidates that were stopped in time mostly remain invisible, so the accounts cannot tell how well the gates work.

## 6. The end of an old version

**In short.** A better version can break a program that was built on the old one. In the example a learning site reads the last line of each answer as a number, and version 2 writes this line differently. Whoever uses a moving name meets such a change without a warning. Whoever uses a fixed name can test first, but only as long as the old version exists. A notice of 60 days costs the team as much compute as 30 training runs. After the date, providers either let requests fail or send them to another model.

Version 2 scores higher, yet one user’s program fails.

### A user whose program breaks

A learning site sends 4,000 exercises a day. Its program reads the last line of each answer and compares it with the solution. Version 1 ends with a plain number, for example 42. Version 2 has read much program code during run F, and it often sets the final result in the marks that are used for code: `` `42` ``.

For a person both lines say the same. The program of the site expects a number, finds another character, and marks the student’s exercise as unreadable. The check of the team is satisfied, since there is a final result.

The site had written “latest” as the name of the model, the moving name. If every answer of version 2 has this form, about 130 could not be read during the first attempt, and about 40 cannot be read on day 70, about 200 on day 71, and all of them on day 73. The site notices it first, and the team hears of it by telephone.

> **Calculation.** The learning site on the moving name: 4,000 requests a day, at 1%: 40 unread answers, at 5%: 200, at 100%: all 4,000; First attempt: 40 + 200 × 10.5 ÷ 24 = 128

Nobody has violated a rule that was written down. The site relied on a habit of version 1, and the team did not know that the habit mattered. Since version 1 is still running, the site replaces “latest” by the fixed name of version 1, and its program works again. It then has time to change its program, and the team adds the sentence “final results may stand in code marks” to the release note.

The same change was measured in a public service. Chen and colleagues sent 50 easy programming tasks to the versions of GPT-4 of March and June 2023 and asked for the code only. An automatic judge tested each answer exactly as it came. The share that it accepted fell from 52% to 10% [Chen et al. 2023e, Figure 9]. The later version placed the marks of a code block before and after the code [Chen et al. 2023e, Figure 9]. When the authors removed everything but the code, the later version solved more tasks than the earlier one, 70% against 52% [Chen et al. 2023e, Section 3.5 Code Generation: Less Adherence to Formatting Instructions]. The fall to 10% therefore measures the form of the answers and not the ability to program. The authors nevertheless count it as a fault, since the instruction had not been followed.

Two protections exist on the user’s side. If a program needs a fixed form, the engine can enforce it for each request (see Lecture 7.1 §7). And a set of the user’s own requests, with the condition that each answer has to satisfy, shows before the change what breaks. Chishti and colleagues propose such contracts and gates for users of hosted models, since providers rarely publish which behaviour has remained compatible [Chishti et al. 2026, 2. Literature Review]. Their own trial, with few prompts, illustrates the proposal and does not test it.

**To remember.** Users come to rely on habits that nobody promised. State the form of an answer that is promised, and let programs request it explicitly.

### Fixed names, moving names, and notice

A provider can offer both kinds of names, and each moves a burden. With a moving name the user always has the newest version and accepts each change without a test. With a fixed name the user decides when to change, but the provider has to keep the old version, and one day it ends.

On day 73 the team announces that version 1 will end on day 133, after 60 days. With little traffic left, version 1 still needs two GPUs, one to answer and one in reserve. Over 60 days this is 2,880 GPU-hours, as much as 30 training runs. Notice has a price, and a team with ten old versions would use a third of its cluster for them.

> **Calculation.** Keeping the old version for the notice of 60 days: 2 GPUs × 24 hours × 60 days = 2,880 GPU-hours; ÷ 96 GPU-hours = 30 training runs; The third GPU of the first week is not counted

On day 126 the records show that two accounts still send 300 requests a day to version 1. The team writes to both. One had forgotten a program that nobody maintains. The other needs three more days for its change. On day 133 version 1 is switched off, and its weights, its artefact, and its tests are kept.

What happens to a request after the last day is a decision as well. It can fail with a clear message, or it can go to another version. A failure is noticed at once and stops the program. A redirection keeps the program running and changes its answers without a sign. The large providers decide differently (Amazon, Bedrock model lifecycle (page)) (Anthropic, model deprecations (page)) (Google, Gemini deprecations (page)) (Microsoft, Foundry model lifecycle (page)) (OpenAI, model deprecations (page)).

| Provider          | A request to a model after its end                                                                                                                                                                                                                                                                    |
|:------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Amazon Bedrock    | fails [Amazon, Bedrock model lifecycle (page), Legacy and end-of-life (EOL) models], unless a private arrangement exists. A change to another model does not happen automatically [Amazon, Bedrock model lifecycle (page), Legacy and end-of-life (EOL) models]                                       |
| Anthropic         | fails [Anthropic, model deprecations (page), Migrating to replacements]                                                                                                                                                                                                                               |
| Google, Gemini    | by rule the model is completely turned off [Google, Gemini deprecations (page), ¶1]. For several models, a request goes automatically to a named successor [Google, Gemini deprecations (page), ¶1], for Gemini 4 Argon only from existing projects [Google, Gemini deprecations (page), ¶1]          |
| Microsoft Foundry | fails [Microsoft, Foundry model lifecycle (page), Lifecycle stages], but standard deployments are moved to another version [Microsoft, Foundry model lifecycle (page), Automatic upgrades], unless the user has excluded this [Microsoft, Foundry model lifecycle (page), Frequently asked questions] |
| OpenAI            | the model is no longer available [OpenAI, model deprecations (page), Model deprecation notice periods], but in some cases dedicated capacity remains possible after the date [OpenAI, model deprecations (page), Model deprecation notice periods]                                                    |

What becomes of a request after the end of a model, as read on 23 December 2026 on the providers’ pages. The lengths of notice are listed in Lecture 0.1 §5.

For generally available models, the regular periods of four of these providers lie between 45 days and 6 months, with exceptions for safety or for legal reasons. The page of Google promises advance notice without a length. Preview versions can end after about two weeks. In June 2026 the suspension of Fable 5 (§5) took effect at once. In our view, a user who depends on one model of one provider therefore needs a second one that has been tested, however long the promised period is.

**To remember.** A moving name accepts changes without a test, and a fixed name postpones them until a date. In our view, a request to an ended version should fail with a clear message, unless the user has agreed to a successor.

### What remains of an old version

The compute of a service is freed on the last day, but the knowledge should stay. The team keeps the artefact of version 1 with its hash, its tests, and its decision note, about 1 GB. Without them, no later question about an answer of version 1 could be examined, and version 3 could not be compared with it.

The reasons that three providers give for withdrawals, and what one of them states about keeping old weights, are told in Lecture 0.1 §5. If weights have been published, the question changes. Their copies stay with everyone who has downloaded them, and no notice ends them. A release of weights has no way back, so all that §4 distributes over stages has to be done before it.

**To remember.** Switching a version off ends its costs. Keep its artefact and its tests, because later questions and later comparisons need them.

## 7. What is known, and what is only practice

**In short.** The arithmetic of this lecture is certain under its assumptions, and the mechanisms are documented by single cases. That a release process as a whole prevents harm is plausible, widespread, and, as far as we found, not measured for large models. No developer that we read publishes the shares and lengths of its stages, the number of stopped candidates, or a comparison of releases with and without a procedure.

A lecture on procedures easily gives the impression that they are proven. Three groups of statements have to be separated.

**Calculated.** How many requests a stage needs, how large a loss the data allow, and what a notice costs follow from stated assumptions. The assumptions are the weak part. In reality the faults of a new version do not strike requests independently, a check also reports good answers, and nobody knows beforehand which share of the broken answers it recognises.

**Observed in single cases.** Four mechanisms of this lecture have been published: a changed form that breaks programs (§6), tests that looked good before a withdrawal (§5), a test that lost its value because it guided the training (§3), and an evaluation under other conditions than those of the service (§4, as the suspicion of its authors). Such cases show that something happens.

**Practice.** Gradual release, a note with a named owner, a period with both versions, and notice before the end are recommended or described by several of the sources. We found no study that compares teams with and without them for services built on large models. The same is true of system cards: they are published widely, but whether they change what users do was not examined in the sources we read.

This uncertainty does not make the practices equal. Some are cheap, such as a hash over the artefact, a margin written down beforehand, and a tested way back. Others are expensive, such as outside tests of severe risks. For the cheap ones a plausible reason is enough, in our view. The expensive ones deserve the evidence that is missing.

**To remember.** The arithmetic is certain only under its assumptions, the mechanisms rest on single cases, and the benefit of the whole procedure has not been measured.

## 8. Summary

**In short.** A version is a tested artefact, a name, and a promise about time. The example went from an unusable run to its first day in service in twelve days. Origin was examined before quality, the artefact was tested instead of the checkpoint, a named person decided, stages found a fault in a setting, and the old version stayed until its users had moved.

- **Origin first.** An affected run is not released, however good its score is. A clean checkpoint and the records of 9.1 made the repetition cheap (§1).
- **The artefact.** Weights in the served form, template, instructions, settings, filters, and engine have one hash. A change of any part is a new artefact (§1).
- **Tests.** A margin is fixed beforehand, and the largest loss that the data allow has to lie below it. The checkpoint’s score is only the reference (§2).
- **Documents.** Ask of each published number which version it describes. Say in your own release note what became worse (§3).
- **Stages.** The number of requests is 1.6 divided by the share of answers that are broken and recognised. The share buys time for the response, and it limits unknown faults if the stage lasts long enough (§4).
- **Launches.** Good tests preceded two published withdrawals. What the tests do not measure belongs in the note (§5).
- **The end.** A moving name accepts changes without a test. Notice costs compute and gives users time to test (§6).

The following list is our own proposal for a small team, and each line answers a question from the example.

| Before          | Question                                                                | Evidence in the note    |
|:----------------|:------------------------------------------------------------------------|:------------------------|
| the tests       | What does the candidate descend from, and are there objections?         | lineage                 |
| the tests       | Which settings differ between evaluation, old version, and new version? | comparison line by line |
| the decision    | Which loss was acceptable, and which is excluded?                       | margin, upper limit     |
| the decision    | What was not tested, and who had doubts?                                | open points             |
| the first stage | Which fault should each stage find?                                     | requests and days       |
| the first stage | How long does the way back take, and who may start it?                  | a measured trial        |
| the last stage  | Who still uses the old version, and until when?                         | accounts, date          |

**To remember.** Know the origin, test what will be served, decide in writing, let the share grow, and keep the way back open.

## 9. Open questions

- **How long should stages last?** No developer that we read publishes the shares, lengths, and stopping rules of its stages, so the numbers of §4 cannot be compared with practice.
- **How can an outsider know what is served?** The study in §3 found no provider whose information allows it. A published hash alone would not suffice, since nobody outside can see what the servers load.
- **How can changes of habits be found before users find them?** The learning site’s program failed because of something that no one had listed. Whether recorded requests can be used for such tests without violating the privacy of users is open.
- **What does a withdrawal cost the users?** Providers state periods of notice. We found no measurement of the work that a change causes or of the programs that stop.

## 10. Check yourself

**Explain**

1.  A colleague says: “The checkpoint passed all evaluations, and we only made it smaller.” Which three questions do you ask before the release?
2.  A check reads every answer at once. Why does the average number of broken answers before its first report not depend on the share of the requests? What does a small share save nevertheless?

**Estimate**

3.  A service receives one million requests a day. A new version breaks one answer in 1,000, and a program recognises a quarter of these. How long does the first stage of 1% need for an alarm with 80% probability, and how many answers are broken by then? The response takes six hours. Compare the broken answers of these six hours at 1% and at 100%.
4.  A quantised copy is compared with its original on 600 questions. It loses 30 and wins 12. The margin is 3 points. Does it pass? (For the standard error see Lecture 1.6 §4.)

**Diagnose**

5.  After a release, the check of single answers is silent, latency is normal, and the scores of the tests are unchanged. One customer reports that all of the answers are useless. Name two possible causes, and what you would ask for.
6.  A system card reports a high rate of refused harmful requests. A user finds that the service answers some of them. Give two explanations in which nobody has written anything false.

**Decide**

7.  The testers have a feeling that a candidate “talks differently”. All conditions are satisfied. You own the release. What do you do?
8.  You offer three old versions besides the current one. Two of them have almost no users. Would you let requests fail after the end, or send them to the current version?

Answers

1.  For example: which tests were repeated on the smaller form, with which margin? Which settings, instructions, and filters does the service use, and are they those of the evaluation? How many single answers changed, and not only the mean? The origin of the checkpoint is a good question as well.
2.  If a check reads every answer at once, its first report comes on average with a certain number of broken answers, 1 ÷ p for a recognised part p. With a small share these only arrive more slowly. This holds if the fault is the same at every share. The small share limits what is broken between the report and the way back. If the stage lasts long enough for complaints, it also limits a fault that no check recognises.
3.  Recognised: 1 in 4,000, so 1.6 × 4,000 = 6,400 requests. At 1%, 10,000 requests a day arrive, so the stage needs about 15 hours. These requests contain about 6.4 broken answers. On average the first report comes earlier, with the fourth broken answer. In six hours, 2,500 requests reach the new version at 1%, and 2.5 answers are broken. At 100% it is 250,000 requests and 250 answers.
4.  The loss is (30 − 12) ÷ 600 = 3.0 points. The standard error is √((42 ÷ 600 − 0.03²) ÷ 600) = 1.07 points, and the largest loss that the data allow is 3.0 + 1.64 × 1.07 = 4.8 points. It does not pass. Here the copy is even shown to be worse, since the loss is almost three standard errors.
5.  The form of the answers has changed and the customer’s program cannot read it, or the customer uses a language, a length, or a function that the tests do not contain. Ask for some requests with the answers of both versions, and for the name under which the model is called.
6.  The rate may describe the model with a filter that is not active in this product, or a snapshot other than the served one. The harmful requests of the test may also be easier to recognise than those of the user, and a high rate still leaves some answered.
7.  The feeling belongs in the note as an open point, with examples from the testers. Ask what it could mean for users, and construct a small test for it. If the possible harm is slight, one can begin with a small share and look at these answers. If it is serious, one waits. Releasing without an entry in the note is the one wrong answer (our view, after the case in §5).
8.  A clear failure is noticed, and a redirection is comfortable but changes the answers silently. For programs we prefer the failure, after a message to the remaining users. A redirection is defensible for people who read the answers themselves, if it has been announced. Any answer that names who notices the change is right.

## 11. Limits of the evidence

The example is invented. Its fault was chosen so that it passes the first stage and is found at the second, and with other numbers it would have been found earlier or not at all. The calculations assume that requests are independent, that the traffic is even, that the check reads each answer at once, and that it never reports a good one. The published accounts are written by the companies concerned, about themselves. The cards were chosen because we hold them and because they appeared within three months, and they do not represent all developers. The pages on the end of models change often and were read on 23 December 2026.

Table of evidence

| Statement                                                                                      | Support                               | Weakness                                                                                            |
|:-----------------------------------------------------------------------------------------------|:--------------------------------------|:----------------------------------------------------------------------------------------------------|
| The average number of broken answers before the first report does not depend on the share (§4) | arithmetic                            | independent requests, the same fault at every share, a check without delay and without false alarms |
| Quantised forms can keep their refusals (§2)                                                   | one developer’s test of its own model | one model, the developer’s own test                                                                 |
| Cards report numbers of different versions (§3)                                                | our reading of four cards             | a choice of cards, not a count                                                                      |
| No provider lets an outsider verify the served model (§3)                                      | a study of nine providers             | published information only, a preprint                                                              |
| A test that guided training lost its value (§3)                                                | the developer’s own account           | one test, an inference by the company                                                               |
| Good tests can precede a withdrawal (§5)                                                       | two companies’ accounts               | two cases, chosen because they were published                                                       |
| A changed form can break programs (§6)                                                         | a measurement on 50 easy tasks        | two versions of one model, 2023                                                                     |
| Procedures of release prevent harm (§7)                                                        | plausibility and use                  | not measured                                                                                        |

**To remember.** The example shows how a release can work. How often published procedures prevent a bad release is not known.

## Further reading

- For the case of April 2025 from the view of the decision: OpenAI’s own account (OpenAI 2025, on sycophancy (second article)).
- For gradual releases in ordinary software: the chapter on canaries in Google’s workbook (Google SRE workbook, canarying releases).
- For the drift of a public service: Chen and colleagues (Chen et al. 2023e).
- For what providers disclose after a release: Abraham and Bucknall (Abraham and Bucknall 2026).
- For the size of a canary: Lecture 7.6 §7. For the test that a change does no harm: Lecture 1.6 §4. For what follows an alarm: Lecture 9.5.

## References

- Abraham and Bucknall 2026. Silent Updates: Measuring and Closing the Post-Deployment Disclosure Gap. https://arxiv.org/abs/2608.11803
- AI Act, consolidated text of 27 July 2026. Consolidated TEXT: 32024R1689 — EN. http://publications.europa.eu/resource/cellar/b1730fb2-8f1c-11f1-9262-01aa75ed71a1.0001.03/DOC_1
- Amazon, Bedrock model lifecycle (page). Model lifecycle. https://docs.aws.amazon.com/bedrock/latest/userguide/model-lifecycle.html
- Anthropic 2025, postmortem. A postmortem of three recent issues. https://www.anthropic.com/research/a-postmortem-of-three-recent-issues
- Anthropic 2026, postmortem of April. An update on Claude Code quality reports. https://www.anthropic.com/engineering/april-23-postmortem
- Anthropic, model deprecations (page). Model deprecations. https://platform.claude.com/docs/en/about-claude/model-deprecations
- Apertus et al. 2026. Apertus 1.5: From Open Text Models to Open Multimodal Reasoners. https://arxiv.org/abs/2610.15542
- Chen et al. 2023e. How is ChatGPT's behavior changing over time?. https://arxiv.org/abs/2307.09009
- Chishti et al. 2026. Test Before You Deploy: Governing Updates in the LLM Supply Chain. https://arxiv.org/abs/2604.27789
- EU AI Act: General-Purpose AI Code of Practice. EU AI Act: General-Purpose AI Code of Practice. https://code-of-practice.ai/
- Gemini 4 Argon. Gemini 4 Argon. https://deepmind.google/models/model-cards/gemini-4-argon/
- Gemini 4 Argon Frontier Safety Framework Report. Gemini 4 Argon Frontier Safety Framework Report. https://storage.googleapis.com/deepmind-media/gemini/gemini_4_argon_fsf_report.pdf
- Google SRE book, product launches. Chapter 27 - Reliable Product Launches at Scale. https://sre.google/sre-book/reliable-product-launches/
- Google SRE workbook, canarying releases. Canarying Releases. https://sre.google/workbook/canarying-releases/
- Google, Gemini deprecations (page). Google AI Studio. https://aistudio.google.com/docs/deprecations
- GPT-5 System Card. GPT-5 System Card. https://cdn.openai.com/gpt-5-system-card.pdf
- GPT-6.3 Astra System Card. GPT-6.3 Astra System Card. https://deploymentsafety.openai.com/gpt-6-3-astra
- Guidelines on obligations for General-Purpose AI providers. Guidelines on obligations for General-Purpose AI providers. https://digital-strategy.ec.europa.eu/en/faqs/guidelines-obligations-general-purpose-ai-providers
- MAI Code 2 and MAI Code 2 Flash. MAI Code 2 and MAI Code 2 Flash. https://microsoft.ai/pdf/MAI-Code-2-And-MAI-Code-2-Flash-Model-Card.pdf?v=3
- Meta, Llama 3.1 model card. meta-llama/llama-models: models/llama3_1/MODEL_CARD.md. https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md
- Microsoft, Foundry model lifecycle (page). Foundry Models lifecycle and support policy. https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirements
- Mitchell et al. 2018. Model Cards for Model Reporting. https://arxiv.org/abs/1810.03993
- OpenAI 2025, on sycophancy (second article). Expanding on what we missed with sycophancy. https://openai.com/index/expanding-on-sycophancy/
- OpenAI 2025, Preparedness Framework v2. Preparedness Framework. https://cdn.openai.com/pdf/18a02b5d-6b67-4cec-ab64-68cdfbddebcd/preparedness-framework-v2.pdf
- OpenAI 2026, IM2 safety case (redacted). Internal Model 2: Reinforcement Learning Safety Case (redacted version). https://cdn.openai.com/pdf/b3c67671-2ae4-4106-bb8d-2ede5fc5b389/im2-reinforcement-learning-safety-case.pdf
- OpenAI 2026, safety cases update. An update on OpenAI’s approach to safety cases. https://openai.com/index/openai-safety-cases-update/
- OpenAI incident report, September 2026. . https://status.openai.com/incidents/01M3Q4RK1SM4EMK445GGPG7C0N/write-up
- OpenAI o3 and o4-mini System Card. OpenAI o3 and o4-mini System Card. https://cdn.openai.com/pdf/2221c875-02dc-4789-800b-e7758f3722c1/o3-and-o4-mini-system-card.pdf
- OpenAI, model deprecations (page). Deprecations. https://developers.openai.com/api/docs/deprecations
- Path to Astra: critical capabilities and frontier safeguards. Path to Astra: critical capabilities and frontier safeguards. https://openai.com/index/path-to-astra/
- Redeploying Claude Fable 5. Redeploying Claude Fable 5. https://www.anthropic.com/news/redeploying-fable-5
- System Card: Claude Mythos Preview. System Card: Claude Mythos Preview. https://www.anthropic.com/document/claude-mythos-preview-system-card
- System Card: Claude Opus 5.6 and Sonnet 5.6. System Card: Claude Opus 5.6 and Sonnet 5.6. https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Williams et al. 2026. Predicting LLM Safety Before Release by Simulating Deployment. https://arxiv.org/abs/2607.07184
