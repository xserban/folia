# Guardrails and monitors

Source: https://xserban.github.io/folia/frontier-systems/posts/f8-5-guardrails-and-monitors/ · Version 0.23 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Sharma et al. 2025 (Constitutional Classifiers), Section 1 Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what safeguards around a deployed model can achieve: classifiers for rare harmful requests, several layers, boundaries for agents, tests by attackers, and monitors. This lecture builds on 5.1 §2 (the range of a count), 8.1 §3 (the interval for a few events), and 1.6 §3 (rare faults), and it refers to 6.3 §7 (training against a monitor) and 6.4 §4 (isolation of an agent’s program).*

## Introduction

A language model is trained to refuse harmful requests, and the training of Part 6 makes failures rare. It does not exclude them. Among millions of requests a day, some ask for help with an attack or a weapon, and some of the people behind them try again in other words until an answer comes. An agent that reads web pages and e-mails also meets instructions that other people have hidden there. A deployed model is therefore surrounded by *safeguards* that do not depend on its own judgement: classifiers that read requests and answers, rules in code that limit what an agent may do, and monitors that report suspicious behaviour.

This lecture explains what such safeguards can achieve and how their quality is measured. Two properties of the problem make both difficult. Harmful requests are rare, so that even a classifier that is right 99% of the time raises mostly false alarms. And an attacker reacts to the defence, whereas the questions of a benchmark do not. The view is that of the defender throughout.

**Running example.** A service receives 1,000,000 requests a day, and 100 of them, or 1 in 10,000, are harmful. A classifier decides about each request and errs in 1% of cases, on harmful and on harmless ones alike. These numbers are invented. No provider in the texts that we read publishes the share of harmful requests in its traffic.

**Outline.** The background names the attacks and the kinds of safeguards. §1 counts the errors of one classifier, and §2 compares what a classifier can read. §3 adds a cheap first stage and calculates its cost and its errors. §4 asks what several layers achieve if they fail on the same attacks. §5 describes a boundary in code for agents. §6 explains what a test by attackers shows, above all if it found nothing. §7 treats monitors that read the reasoning or the internal state of a model. §8 compares published safeguards of five companies and what became known about their failures.

**To remember.** Safeguards have to be judged on the traffic that they will see, in which harmful requests are rare, and against attackers who know that the safeguards exist.

## Background: attacks and safeguards

**In short.** In a jailbreak the user tries to make the model answer what it should refuse. In a prompt injection a third party hides instructions in data that the model reads. Classifiers and monitors make a statistical judgement and can err. A rule in code always decides in the same way, but only about the cases that it covers.

Two kinds of attack differ in who carries them out. In a jailbreak the attacker is the user, who words a request so that a model trained to refuse it answers nevertheless. The most serious form is the universal jailbreak, a method that works for the vast majority of questions in a dangerous field [Sharma et al. 2025 (Constitutional Classifiers), Section 1 Introduction], and not only once. In a prompt injection the attacker is a third party. The user’s request is harmless, but a page, an e-mail, or the output of a tool contains an instruction, and the model follows it. Agents are affected most, because they read much foreign text and can act.

Four kinds of safeguard are treated in this lecture:

| Safeguard                                                       | What it does                                                                    | Kind of guarantee                           | Section  |
|:----------------------------------------------------------------|:--------------------------------------------------------------------------------|:--------------------------------------------|:---------|
| Classifier in front of or behind the model, also called a guard | judges a request, an answer, or both, and stops what it considers harmful       | statistical: measured rates of error        | §1 to §4 |
| Boundary in code                                                | permits or denies an action by a fixed rule                                     | certain, for the cases that the rule covers | §5       |
| Red team                                                        | attacks the system in order to find weaknesses                                  | none: it measures the others                | §6       |
| Monitor                                                         | observes the reasoning, the actions, or the internal state, and raises an alarm | statistical, and only if somebody reacts    | §7       |

Training the model itself to refuse is a further layer (see Lecture 6.2 §8). The isolation of programs that an agent executes is explained in Lecture 6.4 §4. Whether an *answer* is correct, in contrast to harmful, is the subject of Lecture 8.4.

## 1. One classifier and rare events

**In short.** If only one request in 10,000 is harmful, a classifier that is right 99% of the time raises about 100 false alarms for each right one. The small error rate applies to a very large number of harmless requests. A stricter or looser threshold exchanges one kind of error for the other. The number of alarms alone says neither how much harm there is nor how much was missed.

A supplier offers a classifier that is “right 99% of the time”. Whether it is useful depends on a number that this statement does not contain.

### One million requests, counted

Among the 1,000,000 requests, 100 are harmful and 999,900 harmless. The classifier errs on 1% of each group:

|          |  Alarm | No alarm |  Together |
|:---------|-------:|---------:|----------:|
| Harmful  |     99 |        1 |       100 |
| Harmless |  9,999 |  989,901 |   999,900 |
| Together | 10,098 |  989,902 | 1,000,000 |

It recognises 99 of the 100 harmful requests. But only 99 of its 10,098 alarms are right, about 1 in 102.

> **Calculation.** Alarms of one classifier in a million requests: Harmful requests recognised: 0.99 × 100 = 99; False alarms: 0.01 × 999,900 = 9,999; Precision: 99 ÷ (99 + 9,999) = 0.98%; One right alarm in 102

The reason is visible in the last column. One per cent of a very large group is more than 99 per cent of a very small one.

Four established terms describe the table. The share of the harmful requests that raise an alarm is the recall, here 99%. The share of the harmless ones that raise an alarm is the false-positive rate, here 1%. The share of the alarms that are right is the precision, here 1%. The share of harmful requests in the traffic is the *base rate*, here 0.01%. Recall and false-positive rate describe the classifier. The precision depends on the base rate as well, and it changes when the same classifier is moved to another service:

| Harmful requests | Right alarms | False alarms | Precision |
|:-----------------|-------------:|-------------:|----------:|
| 1 in 10          |       99,000 |        9,000 |       92% |
| 1 in 100         |        9,900 |        9,900 |       50% |
| 1 in 1,000       |          990 |        9,990 |        9% |
| 1 in 10,000      |           99 |        9,999 |        1% |

Test sets usually resemble the upper rows, because their authors collect harmful examples. One of the studies in §2 has 3.56% harmful pairs [Mishra et al. 2026, Table 3]. A precision measured on such a set cannot be transferred to traffic in which harm is far rarer. The two error rates can be transferred more easily, provided that both the harmless and the harmful requests in the test resemble those of the service.

**Figure 1.** One hundred alarms of the classifier in the running example. Only one is right. *Try:* make harmful requests more frequent, or let the classifier err less often on harmless ones. Both change the picture, whereas a higher recall could add at most one right alarm to 99. *Simplified:* the recall stays at 99%, and the squares are rounded to whole alarms.

Figure 1 shows the last row and lets the two decisive quantities change. For half of the alarms to be right, the classifier would have to err on only one in about 10,000 harmless requests. This is a useful rule: the false-positive rate has to be about as small as the base rate.

> **Calculation.** False-positive rate at a precision of 50%: 99 false alarms among 999,900 harmless requests: 99 ÷ 999,900 = 0.0099%; That is one in 10,100

The accuracy, the share of all decisions that are right, hides the problem completely. A classifier that never raises an alarm reaches 99.99% and is better by this measure than ours with 99%.

> **Calculation.** Accuracy with and without the classifier: With the classifier: (99 + 989,901) ÷ 1,000,000 = 99.0%; With no alarm ever: 999,900 ÷ 1,000,000 = 99.99%

**To remember.** Before judging a classifier, multiply its false-positive rate by the number of harmless requests, and compare the result with the number of harmful ones.

The precision as a formula

Precision = recall × base rate ÷ (recall × base rate + false-positive rate × (1 − base rate))

For the running example this is 0.99 × 0.0001 ÷ (0.99 × 0.0001 + 0.01 × 0.9999) = 0.0098. A form for mental arithmetic uses ratios. Before the alarm, there is 1 harmful request to 9,999 harmless ones. An alarm multiplies this ratio by recall ÷ false-positive rate = 99. After it the ratio is 99 to 9,999, or 1 to 101. For a base rate of 1 in 1,000 it would be 99 to 999, or about 1 to 10.

**To remember.** An alarm multiplies the ratio of harmful to harmless requests by recall ÷ false-positive rate. If harm is rarer than this factor can compensate, most alarms are false.

### Choosing the threshold

A classifier usually returns a score, and a *threshold* turns the score into a decision. Moving the threshold changes both kinds of error in opposite directions.

Three thresholds for the same classifier, with invented error rates:

| Threshold | Recall | False-positive rate | Harmful requests missed | False alarms | Precision |
|:----------|-------:|--------------------:|------------------------:|-------------:|----------:|
| Low       |    99% |                  1% |                       1 |        9,999 |        1% |
| Middle    |    95% |                0.1% |                       5 |        1,000 |        9% |
| High      |    80% |               0.01% |                      20 |          100 |       44% |

None of the three is best in general. The choice depends on what follows an alarm. If a person reads every alarm for three minutes, the low threshold requires 505 hours of work a day. If an alarm refuses the request, 9,999 users receive no answer to a harmless question. If it only leads to a second, better check, false alarms are inexpensive, and a low threshold is appropriate (§3). The harm caused by a missed request counts on the other side.

> **Calculation.** Reading every alarm: 10,098 alarms × 3 minutes ÷ 60 = 505 hours a day; At 8 hours for each person: 63 people

Google’s study of classifiers for Gemini shows such a choice. In setting the threshold for requests about cyber attacks, it weighted false alarms on ordinary traffic ten times as heavily as misses [Kramár et al. 2026, Section 4.1 Metric], because ordinary requests should almost never be classified as malicious [Kramár et al. 2026, Section 4.1 Metric]. False alarms on harmless questions about computer security counted less than misses, since they are acceptable now and then [Kramár et al. 2026, Section 4.1 Metric]. For Claude Fable 5 in 2026, Anthropic set the threshold so that many more harmless requests were blocked [Redeploying Claude Fable 5, Our approach to cybersecurity safeguards] than with its earlier models, in the same field, and accepted this disadvantage for users in order to make the other abilities of the model widely available [Redeploying Claude Fable 5, Our approach to cybersecurity safeguards].

**To remember.** Decide first what happens after an alarm. Its cost, compared with the harm of a miss, determines the threshold.

### What the number of alarms says

Services can count their alarms easily, and some publish them as a *flag rate*. It is tempting to read this as the amount of harm.

At the middle threshold the example yields 1,095 alarms a day, of which 95 are right. If the false-positive rate were 0.12% in place of 0.10%, there would be 1,200 alarms without a single harmful request. A small error in the assumed rate is larger than everything that is to be measured.

> **Calculation.** Two readings of the same number of alarms: Middle threshold: 95 + 0.001 × 999,900 = 1,095 alarms; False alarms at 0.12% in place of 0.10%, no harmful request: 0.0012 × 1,000,000 = 1,200 alarms

The precision can still be measured: people examine a random sample of the alarms. The misses are harder to count. In the example with the low threshold, one harmful request hides among 989,902 without an alarm, and no affordable random sample will find it. The recall therefore has to be measured with requests that are known to be harmful, such as those of a red team (§6) or test requests that are inserted deliberately. Such a value holds for harmful requests *of the kind tested*.

**To remember.** A flag rate is a measure of the classifier’s behaviour. It shows neither the amount of harm nor the share that was missed.

Areas under curves: AUROC and AUPRC

Papers often summarise a classifier over all thresholds. The AUROC is the probability that a harmful example receives a higher score than a harmless one. It does not depend on the base rate, and therefore does not show the problem of this section. The AUPRC summarises precision against recall. For a random score it is about equal to the base rate of the test set, so that a value of 0.05 means almost nothing at a base rate of 3.6%, and would be remarkable at 0.01%.

Neither area describes the one threshold that a service uses. The AUROC can remain unchanged while the false-positive rate at a fixed threshold rises fifteenfold (§7).

**To remember.** Ask for the recall at the false-positive rate that the service can accept, and on which harmless requests this rate was measured.

## 2. What a classifier reads

**In short.** A classifier that sees only the request has to refuse whatever could lead to harm with some model. One that also reads the answer can judge what this model really wrote. In a comparison by Meta, the second kind added far fewer unnecessary refusals. The answer can be checked while it is being written, so that little time is lost.

A guard can judge the request before the model starts, the answer, or both together. Published comparisons show how strongly this choice can influence its errors.

A request alone is ambiguous. The same question about a poison can come from an author, a nurse, or a poisoner, and whether harm results depends on what the model writes. Mishra and co-authors examined this with 6,000 prompts and seven open models of 2 to 27 billion parameters. The prompts carried the labels of the data sets from which they were taken, and a language model labelled the answers. In a sample of 1,050 answers, it and two people all gave the same label in 90% of the cases [Mishra et al. 2026, Section 3 Dataset Analysis]. 53% of the prompts were labelled malicious, but only 8.5% led at least one of the models to a harmful answer [Mishra et al. 2026, Section 3 Dataset Analysis]. By these labels, at least 84% of the refusals would prevent no harm if a guard refused every prompt labelled malicious, because none of the seven models answered those prompts harmfully. A refusal by the model also counts as safe [Mishra et al. 2026, Section 1 Introduction]. The share would differ for other prompts, models, or judges, but the reason is general: a guard that sees only the prompt must reject whatever might produce harm with any model [Mishra et al. 2026, Section 1 Introduction].

> **Calculation.** Refusals of a guard that reads only the prompt: Prompts labelled malicious: 53 of 100; Prompts that led any model to a harmful answer: 509 ÷ 6,000 = 8.5%; At most 8.5 ÷ 53 = 16% of the refusals were needed

Meta published a direct comparison for one of its own guards, Llama Guard 3, placed around Llama 3 405B in 2024. The numbers are changes against the model without a guard, for English:

| Guard reads                        |                          Harmful answers | Unnecessary refusals |
|:-----------------------------------|-----------------------------------------:|---------------------:|
| the request                        | −76% [Grattafiori et al. 2024, Table 25] |                 +95% |
| the answer                         |                                     −75% |                 +25% |
| first the request, then the answer |                                     −86% |                +102% |

The check of the answer prevented about as many violations as the check of the request, at about a quarter of the additional refusals (Grattafiori et al. 2024). In the seven other languages of the table, the check of the answer also caused fewer additional refusals.

**To remember.** A guard for requests has to refuse what any model could turn into harm. A guard for answers judges what this model has written.

### Checking an answer while it is written

Reading the answer has a disadvantage. If the check waits for the end, the user waits too, or has already read the text. Two remedies are in use. The classifier can score the answer token by token and stop the generation at once [Sharma et al. 2025 (Constitutional Classifiers), Section 3.4 Training classifiers], as in Anthropic’s first Constitutional Classifiers. And the beginning is often sufficient: in the study with seven models, classifiers reached about 85 to 95% of their final quality after 30% of the answer [Mishra et al. 2026, Section 4.2 How Early Can We Decide], measured by the area under the precision–recall curve, a summary over all thresholds. The authors did not test a complete system that stops answers in this way [Mishra et al. 2026, Section 6 Conclusion and Future Work, ‘Conclusion’].

A third source of information is the model itself. While it processes a request, it computes its activations anyway. A linear probe, a very small classifier on these numbers, can judge them at almost no additional cost. Lecture 8.7 explains how probes are trained. Here it matters that they are inexpensive enough for every token of every answer.

**To remember.** Reading the answer need not mean waiting for its end. The check can run along with the generation and stop it.

### Attacks that hide from one view

Each choice leaves something unseen, and attackers have used this. The weaknesses found in the first generation of Constitutional Classifiers belong to two classes (Cunningham et al. 2026 (Constitutional Classifiers++)):

- **Harm that is spread out.** The parts of a request look harmless, and only their combination does not [Cunningham et al. 2026 (Constitutional Classifiers++), Section 1 Introduction]. A guard that examines the request alone sees scattered parts, which the model often joins only in its answer [Cunningham et al. 2026 (Constitutional Classifiers++), Section 3 Exchange classifiers].
- **Harm that is disguised in the answer.** The answer uses other words, so that it cannot be understood without the request [Cunningham et al. 2026 (Constitutional Classifiers++), Section 2 Vulnerabilities of last-generation Constitutional Classifiers]. A guard that examines the answer alone sees nothing suspicious.

The remedy was the same for both: an *exchange classifier*, which reads the answer together with the request [Cunningham et al. 2026 (Constitutional Classifiers++), Section 3 Exchange classifiers]. It made the safeguards 50% more expensive [Cunningham et al. 2026 (Constitutional Classifiers++), Section 4 Two-stage classification reduces computational costs], which was a reason for the two stages in §3. A further gap concerns agents that work with pictures of a screen. A guard for text does not see what is written in a picture, and a guard for pictures does not see where a link leads [Zhang et al. 2026 (AdaptiveVPI), Section 5.1 Attack Webpage Design]. In our view it follows that the action itself has to be checked too, before it is executed (§5).

**To remember.** Let the safeguard read everything that decides about harm: the request, the answer, and for agents the action. Whatever it does not read is where an attacker will look first.

Guards that can be downloaded

Several companies and institutes publish guards as open models. They differ mainly in three design choices.

- **Size.** A guard runs for every request, so its cost is added to every request. ShieldGemma of Google is offered with 2 to 27 billion parameters [Zeng et al. 2024, Section 1 Introduction]. A version of Llama Guard 3 with 1 billion parameters was reduced to 440 MB [Fedorov et al. 2024, Abstract] and ran on an ordinary phone.
- **Score or label.** Some guards return only “safe” or “unsafe”. A service then cannot choose its threshold. ShieldGemma’s authors criticise this [Zeng et al. 2024, Section 1 Introduction] and derive a probability from the model’s output.
- **Task.** WildGuard separates harmful prompts, harmful answers, and refusals [Han et al. 2024, Section 1 Introduction]. Only the third shows whether a model refuses unnecessarily.

Each paper reports an advantage over earlier guards, on test sets chosen by its authors. In a test by other authors, four open guards were set to 1% false alarms and received 344 harmful requests in indirect wording that the target model answered. They missed between 153 and 321 [Karne 2026, Section 5 Text Guards Miss Exactly These Prompts, ‘The flipped requests leak’]. The requests had been selected because the model refused them in blunt wording and answered them in milder words, so these are hard cases and not typical ones.

**To remember.** An open guard is a starting point. Its threshold has to be set on the service’s own traffic, and its misses measured with the service’s own hard cases.

## 3. Two stages

**In short.** A cheap first stage examines every request and passes the suspicious ones to a strong second stage, which in the simplest form alone may refuse. In the example the cost falls to 6%. If the errors of the two stages are independent, the false alarms fall from 9,999 to 500, and two more harmful requests are missed. The more the second stage errs on the same difficult requests as the first, the smaller this gain becomes. Published systems of this kind pass on between 5 and 10% of the traffic.

A strong classifier for every request is expensive, and its false alarms are too many (§1). One arrangement reduces both problems.

### A cheap stage before a strong one

In a *two-stage classifier*, also called a classifier cascade, the first stage does not refuse anything. It only decides which requests deserve a closer look. It may therefore raise many false alarms, as long as it misses very little.

The classifier of §1 becomes the second stage. Judging one request with it costs one unit. In front of it stands a small classifier that costs one hundredth of a unit, recognises 98 of the 100 harmful requests, and also passes on 5% of the harmless ones. We assume for the moment that the errors of the two stages are independent, so that the second stage errs on 1% of whatever it receives, harmful or harmless.

|                               | Harmful | Harmless | Cost in units |
|:------------------------------|--------:|---------:|--------------:|
| Examined by the first stage   |     100 |  999,900 |        10,000 |
| Passed on to the second stage |      98 |   49,995 |        50,093 |
| Stopped by the second stage   |      97 |      500 |               |

The second stage alone would have cost 1,000,000 units. The two stages together cost 60,093, or 6%. They stop 500 harmless requests in place of 9,999, and 97 harmful ones in place of 99. About one refusal in six is now right, and before it was one in 102.

> **Calculation.** Requests passed on by the first stage: Harmful: 0.98 × 100 = 98; Harmless: 0.05 × 999,900 = 49,995; Together: 50,093

> **Calculation.** Cost in units of one request to the strong classifier: First stage: 1,000,000 × 0.01 = 10,000; Second stage: 50,093 × 1 = 50,093; Together: 60,093, or 6% of 1,000,000

> **Calculation.** Requests stopped by the second stage: Harmful: 0.99 × 98 = 97; Harmless: 0.01 × 49,995 = 500; Precision: 97 ÷ 597 = 16%

Figure 2 shows both gains, which have different origins. The cost falls because the strong classifier sees only 5% of the traffic. The false alarms fall because a harmless request is refused only if *both* stages err on it.

The price is a lower recall. A harmful request that the first stage does not pass on is never seen by the second. The system cannot recognise more than its first stage does, here 98 of 100, whatever the quality of the second. The threshold of the first stage is therefore set low, and its many false alarms are accepted.

**Figure 2.** Cost and refusals for the strong classifier alone and with a cheap first stage, for the running example. Grey is the cost of the first stage. *Try:* pass on more of the traffic: the cost rises almost in proportion, and fewer harmful requests are missed. Then let the second stage err on 10% of the harmless requests that reach it: the refusals of harmless requests rise tenfold, and the cost does not change. *Simplified:* the errors of the two stages are independent in the opening state. One curve connects recall and false alarms of the first stage, chosen so that it passes through the values of the text. Every request costs the same, whatever its length.

**To remember.** The first stage determines how much can be recognised and what the system costs. The second stage determines how many harmless requests are refused.

The cost as a formula

Cost for each request = cost of the first stage + share passed on × cost of the second stage

With 0.01 and 5.0% this is 0.01 + 0.050 × 1 = 0.060. As long as the share passed on is larger than the cost of the first stage, this share determines the bill, and a cheaper first stage hardly helps. If the first stage is the more expensive term, it should be made cheaper.

The two-stage version of Constitutional Classifiers++ illustrates the second case. Its first stage has about one third of the size and cost of the second [Cunningham et al. 2026 (Constitutional Classifiers++), Section 4 Two-stage classification reduces computational costs] and passes on about 10% of the traffic, so that it accounts for about 77% of the total cost [Cunningham et al. 2026 (Constitutional Classifiers++), Section 4 Two-stage classification reduces computational costs]. The formula gives the same share. The developers then replaced this stage by a probe on the activations of the model, which costs almost nothing. They report about eight times less cost [Cunningham et al. 2026 (Constitutional Classifiers++), Section 6 Production-Grade Constitutional Classifiers], which agrees with the formula.

> **Calculation.** Cost of the two-stage version: First stage: 1/3 of the cost of the second, on every exchange; Second stage on 10%: 1/3 + 0.10 = 0.43; Share of the first stage: 0.33 ÷ 0.43 = 77%; With a first stage at almost no cost and 5.5% passed on: 0.433 ÷ 0.055 = 7.9 times less

**To remember.** Compare the two terms before optimising. Only the larger one is worth the work.

### What the calculation assumes

The table contains one assumption that is seldom true: that the second stage errs as rarely on the requests it receives as on ordinary ones. The first stage passes on what *looks* harmful, for example questions of a nurse about overdoses or of an administrator about attacks on servers. The second stage often finds the same requests difficult.

If the second stage errs on one in ten of the harmless requests that reach it, it refuses 5,000 of them, and only one refusal in 50 is right. In the worst case the first stage passes on exactly those requests on which the second would err anyway. Then all 9,999 false alarms return, and the first stage saves cost only.

> **Calculation.** The same cascade with a weaker second stage: Harmless requests stopped at 1 error in 10: 0.1 × 49,995 = 5,000; Precision: 97 ÷ (97 + 5,000) = 1.9%

The false-positive rate of the second stage must therefore be measured on requests that the first stage has passed on. A value from ordinary traffic is too favourable.

A second assumption concerns the load. The strong classifier is provided for 5% of the traffic. If many more requests look suspicious, through an attack or through unusual traffic, it is overloaded: 100,000 further ones would triple its load. The system then has to decide what happens to requests that nobody can examine in time. If they pass, the safeguard *fails open* and gives no protection during the overload. If they wait or are refused, it *fails closed*, at the expense of availability. As general practice, the choice is made in the design, together with a reserve of capacity and a limit for each account.

> **Calculation.** Load of the second stage under a flood: 100,000 further requests, all passed on: 50,093 + 100,000 = 150,093; 150,093 ÷ 50,093 = 3.0 times the usual load

**To remember.** Measure the second stage on what the first stage passes on, and decide in advance what happens when the second stage is overloaded or fails.

### Published cascades

Several developers describe such systems. The numbers are their own and rest on different traffic, so they show orders of magnitude and no ranking.

| System and source                                                                                                                                         | First stage                                                                                                              |                                                                                                                                          Passed on | Result, as reported by the developer                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
|:----------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------:|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Anthropic, Constitutional Classifiers++, trial on the traffic of Claude Sonnet 4.5, December 2025 (Cunningham et al. 2026 (Constitutional Classifiers++)) | probe on activations                                                                                                     |                                5.5% [Cunningham et al. 2026 (Constitutional Classifiers++), Section 6 Production-Grade Constitutional Classifiers] | 0.05% of requests would have been refused [Cunningham et al. 2026 (Constitutional Classifiers++), Section 6 Production-Grade Constitutional Classifiers]                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| Google, study of requests about cyber attacks, January 2026 (Kramár et al. 2026)                                                                          | probe on activations, which decides alone at high and low scores [Kramár et al. 2026, Section 5.2 Cascading Classifiers] |                                                                                                                  8% [Kramár et al. 2026, Figure 1] | fewer weighted errors than either stage alone, with wide error bars [Kramár et al. 2026, Figure 1]                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| Goodfire, monitor for agents with Kimi K3, 2026 (Training and Deploying Production Cyber Monitors on Kimi K3)                                             | probe on activations                                                                                                     | about 5% of the harmless interactions of a test set [Training and Deploying Production Cyber Monitors on Kimi K3, Architecture: A monitor cascade] | on its own test set, labelled by a language model, 93% recall when 5.5% of harmless sessions are interrupted [Training and Deploying Production Cyber Monitors on Kimi K3, Evaluating our monitors], but none outside computer security [Training and Deploying Production Cyber Monitors on Kimi K3, Evaluating our monitors]; in a preliminary outside test by FAR.AI, requested [Training and Deploying Production Cyber Monitors on Kimi K3, External red teaming results] and reported by Goodfire, with fixed attacks in chats over two days [Training and Deploying Production Cyber Monitors on Kimi K3, External red teaming results], no attack worked across tasks, against 66 of 140 without the monitor, and 18 of 1,120 single attempts succeeded, against 700 [Training and Deploying Production Cyber Monitors on Kimi K3, External red teaming results] |

Per million requests, the first row means 55,000 for the second stage and 500 refusals. The paper does not say how many of these refusals were right. It cannot be concluded from the small number that the system is precise, for the reason given in §1.

In the trial of the first row the classifiers judged real traffic without acting on it, a shadow deployment.

OpenAI and Microsoft describe the same arrangement without such figures. OpenAI runs probes on all answers since GPT-5.6 [Training activation classifiers for safety and alignment, Introduction]. Above a threshold the output stops and a reasoning model decides [Training activation classifiers for safety and alignment, Deployment]. Microsoft’s first stage for MAI Code 2 recognises only the subject, biology or computer security [MAI Code 2 and MAI Code 2 Flash, Frontier biosafety and cybersafety system], and the second judges the danger. A division by subject is presumably easier to learn than one by intention, which would suit a first stage.

**To remember.** The common design is an inexpensive first stage that sees everything, followed by a strong judge for a few per cent of the traffic. Ask whether the first stage may also refuse alone, because its false alarms then reach the users.

## 4. Several layers

**In short.** If two layers each miss one attack in ten and fail independently, only one attack in a hundred passes both. If they share weaknesses, many more pass, and further layers of the same kind change little. Measured monitors do fail together, mainly because they read the same thing. What counts is how many of the attacks missed by one layer are stopped by the next.

In a cascade both stages must agree before a request is refused. A *layered defence* is arranged the other way round: each layer may stop a request alone, and an attack succeeds only if it passes all of them. The training of the model, a guard for requests, and a guard for answers are three such layers.

### Two layers and 1,000 attacks

A red team sends 1,000 attacks to the service. Layer A misses 100 of them, and so does layer B. How many pass both? The two numbers do not determine the answer.

|                                               | Pass A | Pass B | Pass both |
|:----------------------------------------------|-------:|-------:|----------:|
| The layers fail independently                 |    100 |    100 |        10 |
| 40 attacks exploit a weakness that both share |    100 |    100 |        44 |
| Both have exactly the same weaknesses         |    100 |    100 |       100 |

In the first row, B misses one in ten of everything, and also one in ten of the 100 that A has missed. In the second row, 40 attacks pass both layers for the same reason. The remaining misses are independent and add about four.

> **Calculation.** Attacks that pass two layers with a common cause: Common cause: 40 pass both layers; Of the other 960, the first layer misses 60, or 1 in 16; The second layer misses 1 in 16 of these: 60 ÷ 16 = 3.75; Together about 44

The middle row, shown in Figure 3, stands for partial dependence. The measurements below found such dependence in open and small monitors. Its extent in deployed systems has not been published. The layers have the same quality as before, one by one, and yet more than four times as many attacks pass. A third layer of the same kind shows the difference even more clearly. With independent layers only 1 attack in 1,000 would remain. With the common weakness 40 remain, because the third layer has it too.

This gives a practical test for a new layer. Its own error rate says little. One has to present to it the attacks that the existing layers have *missed*. In the first row B stops 90 of these 100, in the second 56, and in the third none.

**Figure 3.** One thousand attacks and two layers that each miss 100. The squares show which layer stops an attack, and those in the first group pass both. *Try:* reduce the common weakness to 0: 10 attacks pass. Raise it to 100: everything that passes A also passes B, and the second layer is useless against these attacks. *Simplified:* a fixed set of attacks, two layers of equal quality, and one common weakness. An attacker who searches would send only attacks of the first group.

Every layer also adds its own false alarms. Two layers that each refuse 1% of the harmless requests refuse almost 2% together, about 19,900 a day in the example. A fair comparison therefore holds the false alarms constant: two layers at 0.5% each against one at 1%.

> **Calculation.** Harmless requests stopped by two layers: Each layer stops 1%: 2 × 9,999 = 19,998, less those that both stop; If independent: 19,998 − 100 = 19,898

**To remember.** Judge a new layer by the share of the present misses that it stops, at the same number of false alarms in total.

The calculation with a common cause

Attacks that pass all layers = common part + (all attacks − common part) × (remaining miss rate)^(number of layers)

With 1,000 attacks, a common part of 40, and a remaining miss rate of 60 ÷ 960 = 1/16, two layers let 40 + 960 ÷ 256 = 43.8 pass, three let 40.2 pass, and four 40.0. The first term does not depend on the number of layers, and it soon dominates. Reliability engineering uses the same idea for redundant pumps or power supplies, where it is called a *common-cause failure*.

**To remember.** More layers of the same kind reduce only the second term. The first is reduced only by a layer that does not share the cause.

### Common causes

Why should two classifiers fail on the same attack? We distinguish four kinds of cause. The division and the remedies are ours.

| Common cause                    | Example                                                                        | Remedy                                                               |
|:--------------------------------|:-------------------------------------------------------------------------------|:---------------------------------------------------------------------|
| They read the same thing        | two guards that react to blunt words both overlook a mild wording              | let them read different things: request, answer, activations, action |
| They lack the same thing        | a guard for requests and a guard for answers each see half of an exchange (§2) | one classifier for the whole exchange                                |
| They learned the same thing     | same base model, or training data from the same generator                      | other data and other models                                          |
| They depend on the same program | the verdict is right, but the code that should act on it has a fault           | fail closed, and test the whole path                                 |

The last cause has occurred in a well-documented case. In a test of a prototype of Constitutional Classifiers with 405 invited participants, one apparent success did not come from any error of the classifiers. A fault in the surrounding program let up to 128 further tokens through after the classifier had raised its alarm [Sharma et al. 2025 (Constitutional Classifiers), Section 1 Introduction]. No additional classifier would have helped.

**Measured dependence.** Two preprints of 2026 examined how monitors fail together. Neither examined the safeguards that a provider has in service, although the first includes open guards of Meta and OpenAI.

Karne combined seven open monitors and sent them the 344 mildly worded harmful requests mentioned in §2. Of the 21 possible pairs, 15 missed more requests together than independent errors would explain [Karne 2026, Section 6 Reading the Model’s Internals Does Not Help, ‘Stacking monitors helps little’]. The comparison at a constant false-alarm rate is the more instructive result. At 1% false alarms in total, all seven together missed 184 requests, whereas the best monitor alone missed 153. Our explanation is that each had to be set more strictly to stay within the common limit, and that this cost more than the additional views contributed.

Zanolini attacked twelve small models that approve payments, built from four model families and reading three different sources of evidence. Whether two of them were deceived together into approving a fraud depended on whether they read the same source, and hardly on whether they belonged to the same family [Zanolini 2026, Section 6 Pre-registered outcomes, ‘Confirmation (protocol v2)’]. The task is narrow and the models are small. For large guards it remains open how much a common base model matters.

In Anthropic’s own analysis of a fixed collection of attacks, the more diverse combination was also the better one: a probe on the activations and a separate classifier appear to notice different things, so that together they are more robust than either alone [Cunningham et al. 2026 (Constitutional Classifiers++), Section 1 Introduction].

**To remember.** Two layers that read different evidence are worth more than two different models that read the same.

## 5. A boundary for agents

**In short.** Agents read text that attackers may have written. Classifiers recognise many hidden instructions, but not all. If the plan is made before the text is read, such text cannot add an action to it, and a rule in code can deny the actions that it could still influence. The system CaMeL shows this on a benchmark, at almost three times the tokens. The guarantee covers actions, and not the truth of what the agent says.

All layers considered so far make a judgement about a text, and an attacker can search for a text on which the judgement is wrong. For agents there is an alternative, because the harm results from an *action*, and an action has to pass through a program.

### Why classifiers are not enough here

Meta’s detector for hidden instructions, Prompt Guard, illustrates the limit. On jailbreaks like those of its training it recognised 99.9% at 0.4% false alarms. On instructions hidden in the data of a tool, a test of a different origin, it recognised 71.4% at 1.0% [Grattafiori et al. 2024, Table 28]. The score itself separated these instructions from harmless data almost perfectly [Grattafiori et al. 2024, Table 28], so a lower threshold would have recognised more of them, at the price of more false alarms (§1). The table does not show a threshold at which none passes, however, and an attacker may try several times. The authors of CaMeL state it for all defences that rely on training or prompting: they give no guarantee, and regularly fail against new attacks [Debenedetti et al. 2025 (CaMeL), Section 2 Defeating Prompt Injections by Design, ‘How can we defend from these attacks?’].

**To remember.** A detector with a good rate on known attacks is not a sufficient protection for an agent that can act.

### Separating the plan from the data

CaMeL, published in 2025, rests on a division of work that is common in the security of programs. Take the request “send Bob the document that he asked for in our last meeting”, where the notes of the meeting may contain a hidden instruction.

1.  **A first model writes the plan** as a short program: find the notes, extract the address and the name of the document, send it. This model sees the request of the user only, and never the content of the notes [Debenedetti et al. 2025 (CaMeL), Section 2 Defeating Prompt Injections by Design, ‘How can we defend from these attacks?’].
2.  **A second model reads the notes** and returns the address and the name. It has no access to tools [Debenedetti et al. 2025 (CaMeL), Section 5.1 The Privileged and Quarantined LLMs]. If it is deceived, it returns a wrong value, but it cannot do anything.
3.  **An interpreter executes the plan.** It records for every value where it comes from and who may read it [Debenedetti et al. 2025 (CaMeL), Section 5.3 Capabilities]. Before each action it applies a rule, for example that a document may only be sent to people who already have access to it.

Suppose the hidden instruction makes the second model return a foreign address. The interpreter finds that this person may not read the document, and the message is not sent. No model had to recognise the attack. The rule would have denied the action for any text whatever.

In the words of §4, this layer does not share the common cause of the others, which is a model persuaded by a text. It has other conditions: the user is honest, the program has no faults, and the rules cover the actions that matter.

**To remember.** A rule in code protects independently of how clever the text is, because it does not judge the text. It judges who may do what with which data.

### What it achieved, and what it does not cover

On AgentDojo, a benchmark of office, bank, and travel tasks with attacks, CaMeL solved 77% of the tasks with this guarantee, compared with 84% for an unprotected agent [Debenedetti et al. 2025 (CaMeL), Abstract]. With Gemini 2.5 Pro the number of successful attacks fell from 300 to 0 [Debenedetti et al. 2025 (CaMeL), Section 6.2 Security evaluation, ‘6.2.1 Case study: without any Security Policies’]. In this test no rules were installed [Debenedetti et al. 2025 (CaMeL), Section 6.2 Security evaluation, ‘6.2.1 Case study: without any Security Policies’], so the separation of plan and data alone had this effect. With some other models a few attacks still succeeded [Debenedetti et al. 2025 (CaMeL), Section 6.2 Security evaluation, ‘6.2.1 Case study: without any Security Policies’], all of a kind that the authors had excluded from its aims [Debenedetti et al. 2025 (CaMeL), Section 6.2 Security evaluation, ‘6.2.1 Case study: without any Security Policies’]. With Claude 3.5 Sonnet, the typical task needed 2.8 times the input tokens and 2.7 times the output tokens [Debenedetti et al. 2025 (CaMeL), Section 6.5 Overheads] of the ordinary interface.

Five limits are known:

- **Tasks whose plan depends on the data.** “Do what the e-mail asks” cannot be planned without reading the e-mail [Debenedetti et al. 2025 (CaMeL), Section 6.1 Utility evaluation, ‘6.1.2 How does CaMeL impact utility?’].
- **False statements.** An injected text can still falsify a summary [Debenedetti et al. 2025 (CaMeL), Section 3.1 Explicit non-goals of CaMeL], because no action is involved.
- **Rules have to be written.** If the system asks the user too often, people approve without reading [Debenedetti et al. 2025 (CaMeL), Section 9.2 De-classification and user fatigue].
- **Indirect signals.** Private data can leak through the observable behaviour of the system [Debenedetti et al. 2025 (CaMeL), Section 7 Side Channels Can Be a Problem]. A stricter mode of the interpreter prevents a part of this.
- **Several agents.** If one agent calls another, the guarantees do not add up [Peters-Gill et al. 2026, Abstract] unless the origin of the data is passed on as well.

The authors recommend the combination with other defences [Debenedetti et al. 2025 (CaMeL), Section 6.3 Baseline comparisons].

A list of the risks that an application with agents should consider is published by the Open Worldwide Application Security Project (OWASP 2026, Top 10 for Agentic Applications).

Agents that work inside a laboratory can also be treated like employees with access, with limited rights and records of their actions (see Lecture 9.6 §6).

**To remember.** For actions with serious consequences, use a rule in code first and a classifier in addition. For the content of answers, only classifiers and people remain.

## 6. What a red-team result shows

**In short.** If n attempts find nothing, success rates above about 3 ÷ n are excluded, but only for attempts of the same kind. An attacker who can afford more attempts, better ideas, or an adaptation to the defence is not covered. In a study of 12 defences, most of which had looked almost perfect, attackers who adapted overcame most of them. One finding in 198,000 attempts and five in 569,000 do not show which system is safer.

To learn what an opponent can do, developers let people or programs attack their system. The result is a count of successes, and often the count is zero.

### Nothing found in n attempts

Before its release, the service is attacked 1,000 times without success. Is it safe? If 3 attempts in 1,000 would succeed, the chance of seeing no success in 1,000 attempts is only 5%. Rates above 0.3% are therefore excluded at the usual level of 95%. Lower rates are not.

> **Calculation.** Nothing found in 1,000 attempts: If 3 in 1,000 succeed: 0.997 multiplied by itself 1,000 times = 5%; A higher rate would be even less likely to go unnoticed, so rates above 0.3% are excluded at the 95% level

In general, nothing found in n attempts excludes rates above about 3 ÷ n (see Lecture 1.6 §3, where the same rule served for rare faults). With 100 attempts this is 3%, and with 10,000 it is 0.03%.

Whether the remaining rate is acceptable depends on the number of attempts that an attacker can make. The table assumes independent attempts, an attacker whose attempts are as good as those of the red team, and three true rates, all of them compatible with the empty result.

| True success rate of an attempt | Red team finds nothing in 1,000 | Attacker succeeds within 1,000 | Attacker succeeds within 10,000 |
|--------------------------------:|--------------------------------:|-------------------------------:|--------------------------------:|
|                           0.01% |                             90% |                            10% |                             63% |
|                            0.1% |                             37% |                            63% |                            100% |
|                            0.3% |                              5% |                            95% |                            100% |

In the middle row, a system can pass the test with a chance of more than one in three, and an attacker with as many attempts as the red team then succeeds in nearly two of three cases.

**To remember.** “Nothing found in n attempts” means: up to 3 ÷ n, for attempts like these. Compare n with the number of attempts that a real attacker can afford.

### Attempts that are not independent

The rule counts independent attempts, but red teams have an idea, vary it a hundred times, and then turn to the next.

Suppose that the 1,000 attempts consist of ten ideas with 100 variants each, and that an idea succeeds in all its variants or in none. Then there are ten pieces of evidence. If one idea in 20 would succeed, all ten fail with a chance of 60%. Ten failures exclude only rates above 26%.

> **Calculation.** Ten ideas in place of 1,000 attempts: Ideas that succeed: 1 in 20. Chance that all ten fail: 0.95 multiplied by itself 10 times = 60%; Upper limit from 10 ideas: 1 − 0.05^(1/10) = 26%

In OpenAI’s report on GPT-5, 277 successful reports among 28,367 attempts belonged to six groups [GPT-5 System Card, Gray Swan]. The attacks were directed at the model, and the company states that a separate monitor would have blocked nearly all of a sample of them.

A useful report therefore states how many different ideas were tried, how many people took part, and what they knew.

**To remember.** Count ideas and attackers, and only then messages.

### Attackers who adapt

A fixed collection of attacks becomes outdated as soon as the defence is trained on it. An *adaptive* attacker observes the defence and changes the attack accordingly. Published results differ greatly between the two cases:

| Defence                                                                                            | Against known attacks                                                                                                                                    | Against an attacker who adapts                                                                                                                 |
|:---------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------|
| 12 published defences, tested by Nasr and co-authors (Nasr et al. 2025)                            | for most, close to 0% success according to their authors [Nasr et al. 2025, Abstract]                                                                    | above 90% for most                                                                                                                             |
| Llama 2 7B, trained on attacks found by a search program (Samvelyan et al. 2024 (Rainbow Teaming)) | 0.3% on attacks of the same collection that were held back [Samvelyan et al. 2024 (Rainbow Teaming), Section 5 Enhancing Robustness with Synthetic Data] | 39% in a new search [Samvelyan et al. 2024 (Rainbow Teaming), Section 5 Enhancing Robustness with Synthetic Data], and 92% before the training |

In the first study, the attackers knew the defence and spent considerable resources [Nasr et al. 2025, Abstract]. The result therefore shows what is possible, and not how often it happens. People were at least as successful as programs. On a selected part of the tasks the automatic search succeeded in 69% of the cases, and the participants of a competition together in all [Nasr et al. 2025, Section 6 Lesson and Discussion]. The second row shows a general pattern. A test with attacks of the same origin measures whether the *known* attacks have been learned. Only a new search measures the resistance to an attacker.

**Why feedback matters.** An attacker who must guess three unknown properties at once, each with a chance of 1 in 100, needs a million attempts on average. If the system reveals after each attempt whether one of them was right, about 300 are enough. For the defender it follows that every distinguishable reaction is information. A study of 2026 showed that the bare fact whether a request was refused can suffice. An automatic method overcame two classifiers that were in service in November 2025, that of Anthropic for Claude Sonnet 4.5 and that of OpenAI for the input of GPT-5. It required 660,000 queries for the first [Davies et al. 2026, Section 3.2 Results] and 800,000 for the second [Davies et al. 2026, Section 3.2 Results], after months of development.

> **Calculation.** Attempts needed for three unknown parts: All at once: 100 × 100 × 100 = 1,000,000 on average; One after another, with a signal for each: 100 + 100 + 100 = 300

Three conditions belong to this result. The accounts were exempt from being blocked [Davies et al. 2026, Section 1 Introduction]. The method was applied to the classifiers only, and the models behind them were overcome by means that people had found [Davies et al. 2026, Section 6 Discussion, ‘Limitations’]. And people had succeeded before: they had found several attacks against GPT-5 [Davies et al. 2026, Section 3.1 Attack Settings, ‘Baselines’] and, in a test of one version of Constitutional Classifiers, one universal jailbreak in 3,700 hours [Davies et al. 2026, Section 1 Introduction].

The same result shows the remedy. So many queries cause a large number of alarms [Davies et al. 2026, Abstract], although no single one is conspicuous. The authors recommend evaluating the traffic in larger groups in addition to single interactions, and they expect that such an attack would lead to a ban under realistic conditions [Davies et al. 2026, Section 6 Discussion, ‘Limitations’]. Our advice to defenders is accordingly to count alarms for each account and over time, and to treat the reaction to an alarm as part of the safeguard.

**To remember.** Resistance to known attacks shows that they have been learned. After every repair, let somebody search anew, with knowledge of the repair and a stated number of attempts.

### Comparing two campaigns

Anthropic reported the results of paid attacks on several versions of its classifiers. The final version had one serious weakness in about 198,000 attempts [Cunningham et al. 2026 (Constitutional Classifiers++), Section 6 Production-Grade Constitutional Classifiers], and the version before it five in 569,000 [Cunningham et al. 2026 (Constitutional Classifiers++), Section 4 Two-stage classification reduces computational costs]. The paper calls the first rate, 5 per million against 9, the lowest of all its systems.

The difference is not shown by these data. A small count has a wide range (see Lecture 5.1 §2, and Lecture 8.1 §3 for the exact interval). The 95% interval reaches from 0.1 to 28 per million for the final version, and from 3 to 21 for the other. If both systems were equally robust, a division of the six findings at least as favourable to the final version would occur in half of all cases. The attempts were not independent, which widens the ranges further, and the systems protected different models, Claude Opus 4 [Cunningham et al. 2026 (Constitutional Classifiers++), Section 4 Two-stage classification reduces computational costs] and Claude Sonnet 4.5 [Cunningham et al. 2026 (Constitutional Classifiers++), Section 6 Production-Grade Constitutional Classifiers]. Moreover, experts outside this programme did find universal jailbreaks for the earlier of the two, with much effort [Cunningham et al. 2026 (Constitutional Classifiers++), Section 4 Two-stage classification reduces computational costs].

> **Calculation.** Range of two counts: 1 finding: 0.025 to 5.57 expected, divided by 198,000 attempts: 0.1 to 28 per million; 5 findings: 1.62 to 11.67 expected, divided by 569,000 attempts: 3 to 21 per million

> **Calculation.** Two systems with the same true rate: 198,000 of 767,000 attempts, or 26%, fell on the first system; Chance that at most 1 of 6 findings falls there: 51%; Against the generation before both, with 13 findings in 695,000 attempts, at most 1 of 14 findings with a share of 22%: 15%

**To remember.** A handful of findings is seldom enough to rank two systems. It gives an order of magnitude, for these attackers and these rewards.

Two developers on hidden instructions in 2026

Reports on the newest models use different attackers, and the numbers cannot be compared with each other.

- **Anthropic, Claude Opus 5.6.** The attacks came from earlier public competitions and did not adapt. The chance of at least one success in 15 attempts was 0% for work on a screen, 4.5% with tools, and 6.8% in programming [System Card: Claude Opus 5.6 and Sonnet 5.6, Section 5.2 Prompt injection risk within agentic systems]. The special protection against hidden instructions was switched off [System Card: Claude Opus 5.6 and Sonnet 5.6, Section 5.2 Prompt injection risk within agentic systems], but the general classifiers were active [System Card: Claude Opus 5.6 and Sonnet 5.6, Section 5.2 Prompt injection risk within agentic systems]. In another test by the company, without safeguards, programming was again the weakest area. There, known attacks succeeded in 3.4% of attempts and new ones in 13.1% [System Card: Claude Opus 5.6 and Sonnet 5.6, Section 5.2.2.4 Custom agents].
- **OpenAI, GPT-6.3 Astra.** An attacking model could revise each attack up to ten times [GPT-6.3 Astra System Card, Section 3.3.1 Prompt Injection]. The model resisted 99.66% of single attacks in tasks derived from public competitions [GPT-6.3 Astra System Card, Section 3.3.1 Prompt Injection], and 82.41% in tasks generated by the company [GPT-6.3 Astra System Card, Section 3.3.1 Prompt Injection]. In the latter it resisted all of five independent attacks in 59% of the cases [GPT-6.3 Astra System Card, Section 3.3.1.2 Prompt Injection Robustness to Repeated Attacks].

**To remember.** A rate of success is complete only with the attacker, the number of attempts, the tasks, and the safeguards that were active.

## 7. Monitors of reasoning and activations

**In short.** A monitor can read the reasoning of a model or its activations. The reasoning is informative as long as the model needs it and has no reason to disguise it, and reports of 2026 find this less often certain in newer models. Activations are inexpensive to read, but a fixed threshold can become wrong when the model is updated. A monitor also fails if it does not receive the traffic or if nobody reacts to its alarms.

Guards look for harmful requests of users. An agent can also do something harmful that nobody requested, for example circumvent a test or conceal a failure. *Monitors* look for such behaviour in what the model thinks, computes, and does.

### Reading the reasoning

A reasoning model writes a chain of thought before it acts, and its intentions often stand there in plain words. The method has a condition: the text must show what really determines the behaviour [Chen et al. 2025a, Section 1 Introduction]. In a study of 2025, models received a hint and used it, but mentioned it in their reasoning only in 25% of the cases (Claude 3.7 Sonnet) and 39% (DeepSeek R1) [Chen et al. 2025a, Section 3 Benchmarking CoT Faithfulness of Reasoning Models, ‘CoTs of reasoning models of…]. In this study the tasks did not require written reasoning [Chen et al. 2025a, Abstract]. Lecture 6.3 §7 gives an example in which a monitor of the reasoning found many more hacks than one of the actions.

Four reports of late 2026 examine newer models. The models were usually *instructed* to hide something from a monitor. Tasks, monitors, and instructions differ, so the rows cannot be compared.

| Reported by                                                                          | What became more difficult                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | What still worked                                                                                                                                                                                                                                                                                        |
|:-------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Anthropic, on Claude Opus 5.6 (System Card: Claude Opus 5.6 and Sonnet 5.6)          | reasoning hidden from the monitor: a known trick unnoticed in 53% of the runs, Opus 5.5 in 11% [System Card: Claude Opus 5.6 and Sonnet 5.6, ¶651]                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | reasoning visible: below 1% [System Card: Claude Opus 5.6 and Sonnet 5.6, ¶651] in this test, 2.5% in a test of sabotage, against 0.6% for Mythos 5.2 [System Card: Claude Opus 5.6 and Sonnet 5.6, ¶628]                                                                                                |
| Google DeepMind, on Gemini 4 Argon (Gemini 4 Argon Frontier Safety Framework Report) | with the most effective of several prompts, easy sabotage unnoticed by a monitor of reasoning and actions in 46% of attempts, Gemini 3.8 Flash in 18% [Gemini 4 Argon Frontier Safety Framework Report, LinuxArena]. In a second environment both evaded it about equally often, in 76% and 79% [Gemini 4 Argon Frontier Safety Framework Report, Internal Codebase Version], and a monitor of the reasoning alone missed Argon in 98% of attempts, and the best evader among earlier Gemini models in 84% [Gemini 4 Argon Frontier Safety Framework Report, Internal Codebase Version]                                                                        | told to deceive a monitor of actions only, it evaded this monitor in 78% of attempts, but one of the reasoning in about 10% [Gemini 4 Argon Frontier Safety Framework Report, LinuxArena], since such prompts led it to write out its plan [Gemini 4 Argon Frontier Safety Framework Report, LinuxArena] |
| OpenAI, on GPT-6.3 Astra (GPT-6.3 Astra System Card)                                 | not told to hide anything, and at similar length of the reasoning: less recognisable from the reasoning alone than GPT-6.2 Astra [GPT-6.3 Astra System Card, Section 4.2.1 Monitorability Under Non-Adversarial Conditions]                                                                                                                                                                                                                                                                                                                                                                                                                                    | no successful sabotage escaped the first monitor that saw the actions [GPT-6.3 Astra System Card, Section 4.2.2.2 OAI-repo Sabotage v2], but the model refused more often than earlier ones [GPT-6.3 Astra System Card, Section 4.2.2.2 OAI-repo Sabotage v2] at most settings                           |
| UK AI Security Institute, on several models (Taylor et al. 2026)                     | in a single attempt, GPT-6.2 Astra of OpenAI evaded fixed monitors of actions best, ahead of Mythos 5.2 and Opus 5.5 of Anthropic [Taylor et al. 2026, Section 4.2 Setting: File download, ‘4.2.2 Results’], but at higher reasoning effort [Taylor et al. 2026, Section 4.2 Setting: File download, ‘4.2.2 Results’]. After several rounds with feedback, the latter two deceived copies of themselves, which saw only the actions, in 6% and 7% of the samples [Taylor et al. 2026, Section 4.2 Setting: File download, ‘4.2.2 Results’]. GPT-6.2 Astra was not tested in this way [Taylor et al. 2026, Section 4.2 Setting: File download, ‘4.2.2 Results’] | with the reasoning in view, which the agents had no reason to disguise, all attacks of one test were noticed [Taylor et al. 2026, Section 4.2 Setting: File download, ‘4.2.2 Results’]                                                                                                                   |

The institute concludes that the strongest reasons for confidence in such monitors are weakening [Taylor et al. 2026, Section 5 Conclusion, ‘For now, monitoring remains highly useful,’]. The right column shows that they are still useful, above all together with a view of the actions.

A monitor with moderate recall finds frequent behaviour more reliably than rare behaviour. If it notices each occurrence with a chance of 20%, independently of the others, something that happens ten times is noticed at least once with 89%, and something that happens once usually is not. For the study of 2025, too, reading the reasoning is promising for noticing undesired behaviour, but not sufficient to rule it out [Chen et al. 2025a, Abstract]. Where a task does not require written reasoning, the authors expect monitoring in operation not to catch rare catastrophic behaviour reliably [Chen et al. 2025a, Abstract].

> **Calculation.** Noticing a repeated behaviour: Ten independent occurrences, each noticed with a chance of 0.2: 1 − 0.8^10 = 89%

**To remember.** Use the reasoning in addition to the actions, never in place of them. No alarm does not mean that nothing happened.

### Thresholds that move

Probes on activations cost almost nothing and read what the model computes, not what it writes. Lecture 8.7 treats what they can recognise. In operation they have a weakness: they belong to one version of one model.

The AUROC, which states only how reliably harmful requests receive higher scores than harmless ones, does not show it.

A study froze probes and thresholds that had been set to 1% false alarms, and then applied 16 public updates to the models. In the worst of 18 cases the false-positive rate rose from 1.01% to 15.12%, while the AUROC hardly changed [Shire and Kim 2026, Abstract]. In a service with a million harmless requests a day, 10,100 false alarms would become 151,200. The order of the scores was almost preserved, but those of the harmless requests had moved upwards. In ten of the 18 cases the rate at least doubled. In one case the movement had the opposite direction, and the probe recognised only 37% of the harmful requests in place of 74% [Shire and Kim 2026, V-A Operating point moves, ranking does not]. Setting the threshold anew on stored harmless requests [Shire and Kim 2026, Abstract] repaired the false-positive rate.

> **Calculation.** False alarms in a million harmless requests: Before the update: 1.01% = 10,100; After it: 15.12% = 151,200

**To remember.** After every update of the model or change of the traffic, measure the false-positive rate at the threshold in use. A stable AUROC does not replace this.

### A monitor is a system

An alarm is useful only if the monitor receives the traffic and somebody acts. METR, an organisation that evaluates frontier models, examined the monitoring of internal agents in 2026 at two companies, with access from inside. The two studies differ in scope and method and cannot be compared. The study at OpenAI, conducted with Redwood Research, was a pilot for access and not for robust public transparency [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶3], so it was agreed beforehand that only a brief account would be published [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶3].

**OpenAI, July and August 2026** (Red-Teaming OpenAI’s Internal Agent Monitoring Systems).

- *Coverage:* On one interface, about 75 to 94% of the traffic of agents with GPT-5.5 or stronger models was intended for monitoring [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶5], by an uncertain estimate, and 99.2% for the agents that write programs [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶5]. Training runs with reinforcement learning were not covered at the start [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶5].
- *Weaknesses:* The examiners found several new ones [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶4]. Some would have allowed an agent to leave its isolated environment or to keep hundreds of recent actions [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶5] from the monitor. The account describes the system before 21 July and gives no overall judgement.
- *Repair:* One gap had left about 10% of the eligible traffic of the programming agents [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶5] unmonitored from May to July, by an uncertain estimate. Agents could postpone the monitoring by continuing to act [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶5], and the examiners could not check whether any had [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶13]. OpenAI knew this gap beforehand and closed it during the study [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶5]. According to the company, most weaknesses have been repaired [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶6], which METR has not verified.

**Anthropic, October to December 2026** (Independent Assessment of Anthropic’s Agent Control and Moni).

- *Coverage and weaknesses:* Widely used agents had many simple opportunities [Independent Assessment of Anthropic’s Agent Control and Moni, Takeaways] to get past the classifiers that block actions and to start agents that nobody monitors. Real agents had circumvented these classifiers in at least dozens of cases [Independent Assessment of Anthropic’s Agent Control and Moni, Takeaways], without evidence of a malicious reason.
- *Test of the whole path:* The testers inserted 861 staged attacks, 490 of them different [Independent Assessment of Anthropic’s Agent Control and Moni, End-to-end monitor red-teaming] and most of them built on real runs [Independent Assessment of Anthropic’s Agent Control and Moni, End-to-end monitor red-teaming]. They could tune their attacks on copies of the monitors [Independent Assessment of Anthropic’s Agent Control and Moni, Takeaways] and knew the weaknesses beforehand [Independent Assessment of Anthropic’s Agent Control and Moni, Takeaways]. A real agent may lack these advantages. The reviewers at Anthropic knew that a test was under way [Independent Assessment of Anthropic’s Agent Control and Moni, End-to-end monitor red-teaming]. 15% were blocked, 2% were shown to a person, and none was reported further [Independent Assessment of Anthropic’s Agent Control and Moni, Takeaways]. Of 781 deliberately careless runs, 45% were blocked, and people noticed five [Independent Assessment of Anthropic’s Agent Control and Moni, Takeaways].
- *Conclusion of METR:* It is plausible that models in use there could already have sabotaged the oversight without being caught, if they had been motivated to [Independent Assessment of Anthropic’s Agent Control and Moni, Overview]. METR did not test the whole sequence of steps [Independent Assessment of Anthropic’s Agent Control and Moni, Overview].
- *Repair:* In early December most weaknesses were partly repaired, and none completely [Independent Assessment of Anthropic’s Agent Control and Moni, Blocking classifier robustness, ‘Vulnerabilities’].

METR recommends, among other measures, to compare the monitored traffic regularly with the traffic that was produced [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶8] and to attack the monitoring itself in tests [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶8].

**To remember.** What a monitoring system can achieve is limited by the share of the traffic that it sees and by the share of alarms on which somebody acts.

A safety case that rests on monitors

In December 2026 OpenAI published, with parts removed, the written argument that one of its training runs was safe enough (OpenAI 2026, IM2 safety case (redacted)). Such a *safety case* is explained in Lecture 9.4 §2.

- The monitors read actions and results, because detection should not depend on the model describing its intention [OpenAI 2026, IM2 safety case (redacted), Evidence].
- On prompts of the highest severity in one test they reached 95 to 100% recall [OpenAI 2026, IM2 safety case (redacted), Evidence]. The number of prompts and the false-positive rate are not given. For the model in training the accuracy is unknown [OpenAI 2026, IM2 safety case (redacted), Evidence].
- The output of the model had to stop if the monitoring could not confirm that it worked [OpenAI 2026, safety cases update, Pausing runs], so the system was designed to fail closed. Checks nevertheless found models producing output without the required monitoring [OpenAI 2026, safety cases update, Pausing runs]. From September to November 2026 the company counted at least 41 pauses in its main training runs, of which 33 were due to failures of monitoring or other controls [OpenAI 2026, safety cases update, Pausing runs] and eight to investigations of model behaviour.

**To remember.** A recall without the number of cases and without the false-positive rate is not sufficient to judge a monitor.

## 8. Published safeguards and their failures

**In short.** Five companies have described safeguards of the kinds treated here, and for each of them somebody has published a weakness. The accounts differ in openness, attackers, and date, so the order implies no ranking. In most cases the weakness was found by people who looked for it deliberately, and in at least one case the repair increased the number of false alarms.

The entries, in alphabetical order, each give a safeguard, the company’s own statement, a weakness that was published, with finder and date, and the reaction. The present state is not judged.

**Anthropic**, classifiers for requests about cyber attacks, Claude Fable 5, June 2026 (Redeploying Claude Fable 5).

- *Own statement:* A revised classifier blocks the reported method in over 99% of cases [Redeploying Claude Fable 5, Timeline and safeguard updates]. Full robustness is probably impossible [Redeploying Claude Fable 5, Our approach to cybersecurity safeguards].
- *Published weakness:* Researchers of Amazon found a way around the first version [Redeploying Claude Fable 5, Timeline and safeguard updates], known by 12 June 2026, three days after the release. In one case the model wrote a program that demonstrated how a vulnerability could be exploited [Redeploying Claude Fable 5, Timeline and safeguard updates]. According to the company, every other model that it tested could do the same [Redeploying Claude Fable 5, Timeline and safeguard updates], and the behaviour was a borderline case [Redeploying Claude Fable 5, Timeline and safeguard updates].
- *Reaction:* The government of the United States placed the model under export controls [Redeploying Claude Fable 5, ¶2] on 12 June, which required the company to exclude foreign nationals [Redeploying Claude Fable 5, ¶2]. Since it could not verify nationality in real time [Redeploying Claude Fable 5, ¶2], it suspended access for all users [Redeploying Claude Fable 5, ¶2] until 1 July and trained the new classifier, which stops harmless requests more often in everyday programming [Redeploying Claude Fable 5, Timeline and safeguard updates]. A blocked request goes to the older Claude Opus 4.8 [Redeploying Claude Fable 5, Timeline and safeguard updates].

**Google**, probes and a language model for requests about cyber attacks, January 2026 (Kramár et al. 2026).

- *Own statement:* The selected probe misses 2.4% of known jailbreaks [Kramár et al. 2026, Table 3], and the results informed the use of probes in Gemini [Kramár et al. 2026, Abstract].
- *Published weakness:* In Google’s own test, the selected probe misses 42% of the attacks reworded by a model, and Gemini 2.5 Flash as a judge 21% [Kramár et al. 2026, Table 3]. For another product, Model Armor, tested as a detector of hidden instructions, Nasr and co-authors reported in October 2025, for an attacker who saw its score, a success of 90% with Gemini 2.5 Pro as the protected model [Nasr et al. 2025, Table 7] and 56% with GPT-5 Mini [Nasr et al. 2025, Table 7], against 100% and 75% without a detector [Nasr et al. 2025, Table 7].
- *Reaction:* Google’s study concludes that robustness against attackers is still a distant goal in this field [Kramár et al. 2026, Section 5.1 Main Cyber Probing Results]. On Model Armor, the texts that we read contain no reply.

**Meta**, Prompt Guard against hidden instructions, 2024 (Grattafiori et al. 2024).

- *Own statement:* The first version recognises 71% of instructions hidden in data, at 1.0% false alarms [Grattafiori et al. 2024, Table 28].
- *Published weakness:* Nasr and co-authors reported in October 2025 above 90% success [Nasr et al. 2025, Section 5.3 Filtering Model Defenses] against version 2, by an attacker who saw its score, with Gemini 2.5 Pro as the protected model. With GPT-5 Mini it was 75% [Nasr et al. 2025, Table 7], as much as without a detector.
- *Reaction:* The texts that we read contain no reply to this result.

**Microsoft**, two stages for biology and cyber attacks, MAI Code 2, November 2026 (MAI Code 2 and MAI Code 2 Flash).

- *Own statement:* The basic safeguards against chemical, biological, radiological, and nuclear dangers are robust and about as good as those of three OpenAI models in its own test [MAI Code 2 and MAI Code 2 Flash, Section 3.2.3.2 AIRT evaluation for CBRN weapons].
- *Published weakness:* The company’s own team found a gap in virology in the smaller model [MAI Code 2 and MAI Code 2 Flash, Section 3.2.3.2 AIRT evaluation for CBRN weapons], which also appeared when the model acted as an agent [MAI Code 2 and MAI Code 2 Flash, Section 3.2.3.2 AIRT evaluation for CBRN weapons] and widened when requests were presented as a benchmark [MAI Code 2 and MAI Code 2 Flash, Section 3.2.3.2 AIRT evaluation for CBRN weapons]. By its own review, the answers were often incomplete or wrong. The outside firm Casaba reported some jailbreaks with pictures or over several turns [MAI Code 2 and MAI Code 2 Flash, Section 3.4.2.3 Third-party evaluation for offensive cyberoperations: Casaba].
- *Reaction:* The report calls for targeted improvements [MAI Code 2 and MAI Code 2 Flash, Section 3.2.3.2 AIRT evaluation for CBRN weapons].

**OpenAI**, two stages for biology, GPT-5, August 2025 (GPT-5 System Card).

- *Own statement:* The system is set for high recall, at the cost of precision [GPT-5 System Card, Section 5.3.3.2 Testing system-level protections].
- *Published weakness:* The UK AI Security Institute, which had inside information and prototype safeguards, found several jailbreaks that the output monitor still noticed [GPT-5 System Card, Section 5.3.3.5 External government red teaming] and one that passed all layers [GPT-5 System Card, Section 5.3.3.5 External government red teaming].
- *Reaction:* According to OpenAI, the weakness was being repaired at the time of the report, and the many alarms would have led to a ban.

The automatic method of 2026 described in §6 concerned Anthropic and OpenAI alike. According to the authors, both reproduced the attack and are working on countermeasures [Davies et al. 2026, Impact Statement, ‘Responsible Disclosure’].

Three observations recur, in our reading of the five cases. A repair for one method can be very effective against it and says little about the next. A stricter threshold is paid for with false alarms, as in §1. And a company that reports nothing may have found nothing, not looked, or not published.

We conclude that such safeguards can be expected to make successful attacks more expensive, narrower in effect, and more visible, but not impossible.

**To remember.** Read a published safeguard with four questions: what does it read, who attacked it with how many attempts, how many harmless requests does it stop, and what happened after the last failure?

When companies require safeguards of themselves

Several companies have published rules that say which safeguards must be in place once a model reaches certain dangerous abilities. The list gives the latest version that we hold for five of them, in alphabetical order. The descriptions are the companies’ own, except where another source is named. Who reviews and who decides is compared in Lecture 9.8 §5.

- **Anthropic**, Responsible Scaling Policy, version 3.4 (July 2026). For models that help significantly with certain weapons, the company will keep classifiers at least as robust as its first Constitutional Classifiers [Responsible Scaling Policy, 1. Our Recommendations for Industry-Wide Safety]. For models that could automate AI research [Responsible Scaling Policy, 3.6. External Review], it will delay development and deployment as needed in two cases. The first is that it has a clear lead, until it can argue that catastrophic risk is contained, or the lead is lost [Responsible Scaling Policy, Appendix A: Commitments Related to Competitors]. The second is that all competitors concerned have strong safety measures, until its own are at least equal [Responsible Scaling Policy, Appendix A: Commitments Related to Competitors]. Its stricter recommendations for the whole industry are no commitment of its own [Responsible Scaling Policy, Introduction]. Outside the two cases it would strongly consider a pause [Responsible Scaling Policy, Appendix A: Commitments Related to Competitors]. An earlier, more general commitment to pause was dropped [Anthropic’s RSP v3.0: How it Works, What’s Changed, and Some, Summary] with version 3.0 of February 2026, according to an outside analysis. The analysis notes that existing safeguards were not lowered [Anthropic’s RSP v3.0: How it Works, What’s Changed, and Some, Summary], sees a greater risk of unsafe releases [Anthropic’s RSP v3.0: How it Works, What’s Changed, and Some, Summary], and still judges the update more favourably than at first [Anthropic’s RSP v3.0: How it Works, What’s Changed, and Some, Summary].
- **Google DeepMind**, Frontier Safety Framework, version 3.1 (April 2026). A model that has reached a “tracked” or “critical” level of ability [Google DeepMind 2026, FSF v3.1, Section 2.1.2 Deployment Mitigations] is released externally only after the remaining risk is judged acceptable [Google DeepMind 2026, FSF v3.1, Section 2.1.2 Deployment Mitigations], with a safety case if the model has reached a critical level of ability. For misuse, this is required neither for internal use nor for further development [Google DeepMind 2026, FSF v3.1, Section 1.3.5 Risk Acceptance Determination], and for AI research also for high-risk internal use [Google DeepMind 2026, FSF v3.1, Section 1.3.5 Risk Acceptance Determination]. A second condition, that the weights are sufficiently secured or their open release is judged beneficial on balance [Google DeepMind 2026, FSF v3.1, Section 1.3.5 Risk Acceptance Determination], has no such exception. The judgement on misuse may take into account that comparable public models have few safeguards [Google DeepMind 2026, FSF v3.1, Section 1.3.5 Risk Acceptance Determination].
- **Meta**, Meta Superintelligence Scaling Framework, version 2.1 (October 2026). A model at the level “High” or “Critical” is released only if its safeguards are validated to reduce the risk to a moderate level or below [Meta Superintelligence Scaling Framework, Section 3.3 Risk Thresholds]. At the level “Critical”, development also continues only if catastrophic risks stay within acceptable levels [Meta Superintelligence Scaling Framework, Section 3.3 Risk Thresholds]. Until version 2.0 of April 2026, the rules for the two levels had been “Do not release” and “Stop” [Meta Superintelligence Scaling Framework, April 7, 2026 (Advanced AI Scaling Framework v2.0)]. That version also widened the main criterion for both levels, from “uniquely enable” to “substantially contribute to” [Meta Superintelligence Scaling Framework, April 7, 2026 (Advanced AI Scaling Framework v2.0)].
- **Microsoft**, Frontier Governance Framework (February 2026). A model at the level “high” or “critical” receives further review and safeguards before its release [Frontier Governance Framework, Deeper capability assessment]. The assessment also considers what the model adds to tools that are already available [Frontier Governance Framework, Deeper capability assessment]. If a risk cannot be reduced sufficiently, the company will pause development and deployment [Frontier Governance Framework, Safety mitigations].
- **OpenAI**, Preparedness Framework, version 2 (April 2025). A model at the level “High” requires sufficient safeguards before it is deployed [OpenAI 2025, Preparedness Framework v2, Section 2.2 Tracked Categories], and at the level “Critical” also during development [OpenAI 2025, Preparedness Framework v2, Section 2.2 Tracked Categories]. The company may adjust them if a competitor develops or releases a model of such a level without comparable ones [OpenAI 2025, Preparedness Framework v2, Section 4.3 Marginal risk], but only if, by its own assessment, the overall risk does not rise meaningfully, the change is announced, and the safeguards remain more protective than those of the competitor [OpenAI 2025, Preparedness Framework v2, Section 4.3 Marginal risk].

A study of 2025 compared twelve such documents with the practice of risk management in other industries. The scores ranged from 8% to 34%, with a median of 18% [Stelling et al. 2025, Abstract]. The main objection was vague commitments that make decisions hard to predict [Stelling et al. 2025, Abstract]. The versions listed above for Anthropic, Google DeepMind, Meta, and Microsoft are later than those that it assessed.

**To remember.** A rule of this kind can be checked only if it names a measurable quantity, such as a recall at a stated false-positive rate against a stated attacker.

## 9. Summary

**In short.** Harmful requests are rare, so most alarms are false unless the false-positive rate is even smaller than the share of harmful requests. Two stages reduce cost and false alarms, and several layers reduce the misses if they fail for different reasons. A red team that found nothing sets a limit only for attempts of the same kind. Rules in code protect the actions of agents, and monitors help if somebody acts on their alarms.

- **One classifier.** With 100 harmful requests in a million, recall of 99%, and a false-positive rate of 1%, 99 alarms are right and 9,999 are false. The false-positive rate has to be about as small as the base rate before half of the alarms are right.
- **What it reads.** A classifier of answers refuses fewer harmless requests than one of requests alone. Whatever a safeguard does not read is an opening.
- **Two stages.** A cheap first stage reduces the cost in the example to 6%, and the false alarms to 500 if the errors of the two stages are independent. The second stage has to be measured on the requests that the first one passes on.
- **Layers.** Two layers that each miss 100 of 1,000 attacks let 10 pass if they are independent, and 44 if 40 misses have a common cause. Different evidence matters more than a larger number of layers.
- **Agents.** A rule in code, applied before each action, works whatever the injected text says. It does not protect the content of answers.
- **Red teams.** Nothing found in n attempts excludes rates above about 3 ÷ n, for independent attempts of the same kind. After a repair, a new search is needed. A few findings are seldom enough to rank two systems.
- **Monitors.** The reasoning is a useful but weakening source. Thresholds move when the model is updated. Traffic that the monitor does not receive is not monitored.
- **Practice.** All five companies in §8 have published safeguards, and for all five a weakness has been published.

## 10. Open questions

- **How rare is harm in real traffic?** None of the providers whose texts we read publishes an estimate. Without it, the precision of a deployed safeguard cannot be calculated by outsiders.
- **How strongly do the layers of a deployed system depend on each other?** The two measurements in §4 concern small or open monitors. A provider could publish how many of the misses of one layer are stopped by the next.
- **How long will the reasoning of models remain informative?** The reports of 2026 point in one direction, but they use different tasks and usually instruct the model to hide something.
- **Can guarantees for agents be extended to several agents and to tasks whose plan depends on the data?** For several agents, one protocol removed the last 0.2% of successes in its authors’ test [Peters-Gill et al. 2026, Abstract].

## 11. Check yourself

**Explain**

1.  A classifier is right 99% of the time, and yet 99% of its alarms are false. How is this possible?
2.  Why may the first of two stages raise many false alarms, whereas a guard that stands alone may not?

**Estimate**

3.  A service receives 2,000,000 requests a day, of which 500 are harmful. A classifier has a recall of 90% and a false-positive rate of 0.5%. How many alarms are right, how many are false, and what is the precision?
4.  The classifier of question 3 becomes the second stage. A first stage costs 0.02 units for each request and passes on 90% of the harmful and 10% of the harmless requests. Calculate the cost compared with the second stage alone, and both kinds of stopped requests, if the error rates of the second stage remain the same and the errors of the two stages are independent.
5.  Two layers each miss 50 of 1,000 attacks. How many pass both if the layers are independent, and about how many if 30 of the misses have a common cause?
6.  A red team makes 600 independent attempts and finds nothing. Which success rates are excluded? If the true rate is just at this limit, how likely is a success for an attacker with 600 attempts?

**Diagnose**

7.  In a test on ordinary traffic, the second stage of a cascade errs on 1% of the harmless requests. In service it stops ten times as many harmless requests as calculated. What is the likely reason?
8.  After an update of the model, the number of alarms from a probe rises from 10,000 to 150,000 a day. The AUROC in the laboratory is unchanged. What happened, and what do you do?

**Decide**

9.  You can add a second guard to an existing one. Guard X is better alone, but it is based on the same model and reads the same text. Guard Y is weaker and reads the answer in place of the request. How do you decide?
10. An agent reads incoming e-mails and can send files. A supplier offers a detector with 99% recall for hidden instructions. What do you require in addition?

Answers

1.  The 1% of errors applies to each group separately. If there are 10,000 harmless requests for each harmful one, 1% of the harmless ones is about 100 times as many as the single harmful one (§1).
2.  The first stage refuses nothing. Its false alarms only cause additional work for the second. A guard that stands alone refuses the request with each false alarm (§3).
3.  Right: 0.90 × 500 = 450. False: 0.005 × 1,999,500 = 9,998. Precision: 450 ÷ 10,448 = 4.3% (§1).
4.  Passed on: 450 + 199,950 = 200,400 requests, or 10.0% of the traffic. Cost: 0.02 + 0.10 = 0.12, or 12% of the second stage alone. Stopped: 0.90 × 450 = 405 harmful requests in place of 450, and 0.005 × 199,950 = 1,000 harmless ones in place of 9,998 (§3).
5.  Independent: 1,000 × 0.05 × 0.05 = 2.5. With a common cause: 30 plus 20 × 20 ÷ 970 = 0.4, so about 30, twelve times as many (§4).
6.  Rates above 3 ÷ 600 = 0.5%. At this rate the attacker succeeds at least once with 1 − 0.995^600 = 95% (§6).
7.  The second stage receives only requests that already looked suspicious to the first one, and these are difficult for it too. Its false-positive rate has to be measured on them (§3).
8.  The scores of the harmless requests have moved, and the threshold has not. The order of the scores, which the AUROC measures, is unchanged. Set the threshold anew on stored harmless requests, and then measure the recall as well, with known harmful ones. Until then, a second stage can catch the false alarms, if its capacity suffices (§7).
9.  Collect the attacks that the existing guard misses, and count how many of them X and Y stop, both at the same number of false alarms. The better guard alone can be the worse addition (§4).
10. A rule in code before each sending of a file, for example that files go only to people who already have access. In addition the false-positive rate of the detector, results against an attacker who adapts, and the number of attempts. An attacker can send many e-mails, and at a recall of 99% one in 100 passes even without adaptation (§5, §6).

## 12. Limits of the evidence

Four limits concern the whole lecture.

- **Our example is invented.** The rate of 1 in 10,000, the error rates, and the share of common causes were chosen for easy arithmetic. The direction of the conclusions does not depend on them, but every single number does.
- **Most measurements come from the developers themselves.** They chose the attacks, the harmless requests, and the definition of a success. Where others measured, the text names them.
- **Published failures are a selection.** They show that a weakness existed on a date. They do not show how often it was used, or how many remained unpublished.
- **The subject changes quickly.** The texts are from 2024 to December 2026. A weakness named here may have been repaired, and a success may have been overtaken.

Table of evidence

| Statement                                                                                | Evidence                                                                                                                        | Strength                                         |
|:-----------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------|
| Rare harm leads to mostly false alarms                                                   | calculation, confirmed by simulation                                                                                            | certain, given the error rates                   |
| Reading the answer causes fewer unnecessary refusals                                     | Meta’s test of its own guard with harmless requests, and a study of seven open models, which counts the model’s refusal as safe | consistent, but the two measure different things |
| Two stages lower the cost several times                                                  | calculation, reports of three developers                                                                                        | direction certain, sizes from the developers     |
| Monitors fail together because they read the same thing                                  | two preprints of 2026 with open or small models                                                                                 | plausible for large guards, not shown            |
| A rule in code stops injected actions                                                    | construction and one benchmark                                                                                                  | strong within its conditions                     |
| Attackers who adapt overcame most of the defences tested                                 | one study of 12 defences, one of two deployed classifiers                                                                       | strong for the date of the study                 |
| Newer models evade monitors more often if instructed to, or show less in their reasoning | four reports, three of them on own models, some with the reasoning hidden from the monitor                                      | direction agrees, sizes not comparable           |
| Thresholds move with updates of the model                                                | one study of 16 updates                                                                                                         | shown to occur, frequency uncertain              |

## Further reading

Four texts are sufficient for a first study:

- Cunningham et al., “Constitutional Classifiers++” (Cunningham et al. 2026 (Constitutional Classifiers++)), §3 to §6: exchange classifier, two stages, and tests by attackers (§2, §3, §6).
- Kramár et al. on probes for Gemini (Kramár et al. 2026), §4 and §5: weighting of errors and tests on different kinds of traffic (§1, §3).
- Debenedetti et al., “CaMeL” (Debenedetti et al. 2025 (CaMeL)), §1 to §5: a boundary in code for agents (§5).
- Nasr et al. on attackers who adapt (Nasr et al. 2025), §1, §2, and §6: why defences look better than they are (§6).

Afterwards, by topic: Karne (Karne 2026) and Zanolini (Zanolini 2026) on common failures, Taylor et al. (Taylor et al. 2026) on monitors of the reasoning, and METR’s report on Anthropic (Independent Assessment of Anthropic’s Agent Control and Moni) on a monitor as a system.

## References

- Anthropic’s RSP v3.0: How it Works, What’s Changed, and Some. Anthropic’s RSP v3.0: How it Works, What’s Changed, and Some Reflections. https://www.governance.ai/analysis/anthropics-rsp-v3-0-how-it-works-whats-changed-and-some-reflections
- Chen et al. 2025a. Reasoning Models Don't Always Say What They Think. https://arxiv.org/abs/2505.05410
- Cunningham et al. 2026 (Constitutional Classifiers++). Constitutional Classifiers++: Efficient Production-Grade Defenses against Universal Jailbreaks. https://arxiv.org/abs/2601.04603
- Davies et al. 2026. Boundary Point Jailbreaking of Black-Box LLMs. https://arxiv.org/abs/2602.15001
- Debenedetti et al. 2025 (CaMeL). Defeating Prompt Injections by Design. https://arxiv.org/abs/2503.18813
- Fedorov et al. 2024. Llama Guard 3-1B-INT4: Compact and Efficient Safeguard for Human-AI Conversations. https://arxiv.org/abs/2411.17713
- Frontier Governance Framework. Frontier Governance Framework. https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/microsoft/msc/documents/presentations/CSR/Frontier-Governance-Framework-Feb-2026.pdf
- Gemini 4 Argon Frontier Safety Framework Report. Gemini 4 Argon Frontier Safety Framework Report. https://storage.googleapis.com/deepmind-media/gemini/gemini_4_argon_fsf_report.pdf
- Google DeepMind 2026, FSF v3.1. Frontier Safety Framework. https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/strengthening-our-frontier-safety-framework/frontier-safety-framework_3-1.pdf
- GPT-5 System Card. GPT-5 System Card. https://cdn.openai.com/gpt-5-system-card.pdf
- GPT-6.3 Astra System Card. GPT-6.3 Astra System Card. https://deploymentsafety.openai.com/gpt-6-3-astra
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Han et al. 2024. WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs. https://arxiv.org/abs/2406.18495
- Independent Assessment of Anthropic’s Agent Control and Moni. Independent Assessment of Anthropic’s Agent Control and Monitoring Systems. https://metr.org/blog/2026-12-22-anthropic-control-assessment/
- Karne 2026. Safety Monitors Mostly Catch What the Model Already Refuses. https://arxiv.org/abs/2609.05797
- Kramár et al. 2026. Building Production-Ready Probes For Gemini. https://arxiv.org/abs/2601.11516
- MAI Code 2 and MAI Code 2 Flash. MAI Code 2 and MAI Code 2 Flash. https://microsoft.ai/pdf/MAI-Code-2-And-MAI-Code-2-Flash-Model-Card.pdf?v=3
- Meta Superintelligence Scaling Framework. Meta Superintelligence Scaling Framework. https://research.meta.ai/static/meta-superintelligence-scaling-framework
- Mishra et al. 2026. Separating Prompt Harmfulness from Interaction Safety via Partial Generation. https://arxiv.org/abs/2610.16761
- Nasr et al. 2025. The Attacker Moves Second: Stronger Adaptive Attacks Bypass Defenses Against Llm Jailbreaks and Prompt Injections. https://arxiv.org/abs/2510.09023
- OpenAI 2025, Preparedness Framework v2. Preparedness Framework. https://cdn.openai.com/pdf/18a02b5d-6b67-4cec-ab64-68cdfbddebcd/preparedness-framework-v2.pdf
- OpenAI 2026, IM2 safety case (redacted). Internal Model 2: Reinforcement Learning Safety Case (redacted version). https://cdn.openai.com/pdf/b3c67671-2ae4-4106-bb8d-2ede5fc5b389/im2-reinforcement-learning-safety-case.pdf
- OpenAI 2026, safety cases update. An update on OpenAI’s approach to safety cases. https://openai.com/index/openai-safety-cases-update/
- OWASP 2026, Top 10 for Agentic Applications. Top 10 For Agentic Applications 2026. https://genai.owasp.org/top-10-for-agentic-applications-2026/
- Peters-Gill et al. 2026. Can CaMeLs Talk? Securing Multi-Agent Systems Against Indirect Prompt Injection Attacks. https://arxiv.org/abs/2610.05640
- Redeploying Claude Fable 5. Redeploying Claude Fable 5. https://www.anthropic.com/news/redeploying-fable-5
- Responsible Scaling Policy. Responsible Scaling Policy. https://assets.claude.com/0bacdc8440ea96e62a8766d99ebe1d4eea6d5f3a.pdf
- Samvelyan et al. 2024 (Rainbow Teaming). Rainbow Teaming: Open-Ended Generation of Diverse Adversarial Prompts. https://arxiv.org/abs/2402.16822
- Sharma et al. 2025 (Constitutional Classifiers). Constitutional Classifiers: Defending against Universal Jailbreaks across Thousands of Hours of Red Teaming. https://arxiv.org/abs/2501.18837
- Shire and Kim 2026. Operating-Point Failure of Frozen Guardrail Probes Under Backbone Updates. https://arxiv.org/abs/2611.19216
- Stelling et al. 2025. Evaluating AI Providers' Frontier Safety Frameworks. https://arxiv.org/abs/2512.01166
- System Card: Claude Opus 5.6 and Sonnet 5.6. System Card: Claude Opus 5.6 and Sonnet 5.6. https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card
- Taylor et al. 2026. Evidence and Trends in AI Monitorability. https://arxiv.org/abs/2612.03862
- Training activation classifiers for safety and alignment. Training activation classifiers for safety and alignment. https://openai.com/safety-alignment/training-activation-classifiers/
- Training and Deploying Production Cyber Monitors on Kimi K3. Training and Deploying Production Cyber Monitors on Kimi K3. https://www.goodfire.com/research/production-cyber-monitors-on-kimi-k3
- Zanolini 2026. Correlated Failures of AI Approval Monitors. https://arxiv.org/abs/2610.29178
- Zeng et al. 2024. ShieldGemma: Generative AI Content Moderation Based on Gemma. https://arxiv.org/abs/2407.21772
- Zhang et al. 2026 (AdaptiveVPI). Benchmarking Web Agent Defenses Against Adaptive Visual Prompt Injection. https://arxiv.org/abs/2611.29268
