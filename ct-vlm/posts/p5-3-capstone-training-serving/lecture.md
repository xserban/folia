# Tests before Release and Clinical Use

Source: https://xserban.github.io/folia/ct-vlm/posts/p5-3-capstone-training-serving/ · Version 0.24 (2026-12-28) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Wang et al. 2026d, Table 9], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains which tests a report generator for chest CT needs before a hospital uses it, why the conditions are fixed before the results are known, and what the studies with radiologists show. A closed box holds a table of evidence for looking up, and the text can be understood without it. The lecture assumes Lecture 1.3 on F1 and uncertainty and Lecture 4.4 on the evaluation of reports. It describes rules for medical products by the texts we could read and is no legal advice.*

## Introduction

A report generator has been trained, and its scores look good. May a hospital now use it? The scores were measured by the team that built it, on stored scans, with a program made for tests. In the hospital the scans come from the scanner of today, another program runs the model, and a radiologist with other work to do reads the draft. Each of these changes can alter the result, and none of them appears in the scores.

The earlier lectures explained how reports are scored, how one finds out whether they depend on the scan, and which errors remain. This lecture asks which of these tests a hospital needs before it uses a system, in what order, and what result is good enough. The last question is the hardest. The authors of the papers in this series report what they measured. They rarely say below which value they would have stopped.

Three questions follow.

- Who decides that a result is good enough, and when?
- Is the system that was tested the one that will run?
- What do the studies with radiologists show, and what do they leave open?

**Running example.** The constructed hospital of this series has trained a report generator on 2,200 of its own chest CTs and keeps 400 others for the final test. The system runs on one graphics processor (GPU) with 48 GB. Radiologists are to receive its drafts, check them against the scan, and sign the result. The constructed scan contains a small pericardial effusion. This is fluid in the sac around the heart, which can press on the heart if there is much of it or if it grows fast. The finding is rare. How many scans does the hospital need to know whether its system finds such effusions?

**Outline.** The background follows one scan from the archive to the signed report. §1 explains why the conditions for a release are written down before the test, and shows with one set of answers how much the choice of an average can hide. This is the main calculation. It also shows how to find a condition when no source gives one. §2 lists the tests of the reports. §3 is about the program that runs, with fewer bits or on another server. §4 describes the studies with radiologists. §5 treats the place in the hospital, the rules for medical products as far as we hold official texts, and what can be watched after the start.

**To remember.** Before you look at any score, write down the use, the test, and the result at which you would not release the system. If you cannot name such a result, the test cannot fail and decides nothing.

## Background

**In short.** Between the scanner and the signed report lie seven steps. The model carries out one of them. A test covers only the steps that it runs through, and a benchmark on stored volumes covers a single one.

### From the scan to the signed report

The images of a scan are stored in the standard format DICOM in the archive of the hospital, called PACS. One examination usually contains several series, for example with thin and with thick slices, and a rule has to choose the one that the model expects. A program then prepares the volume. It converts the values to Hounsfield units, turns the scan into the right orientation, and resamples it (see Lecture 1.1 §2 to §5). The model writes a draft. The draft is stored and appears beside the images when a radiologist opens the case from the worklist, the list of examinations that wait to be read. The radiologist reads the scan, corrects the draft, and signs the report.

An error in an early step reaches all later ones. If the wrong series is chosen, or if the preparation mirrors the scan, the model receives an image on which it was never tested. The draft can still look like a usual report.

Five kinds of test differ in the steps that they include. A benchmark on stored volumes tests the model alone. A test of the running program sends stored scans of the hospital through the program that will be used later. In a silent run, new scans pass through the system while nobody who treats patients sees the output. A study with readers adds the radiologists. After the start, all steps run. Figure 1 shows which steps each of them covers.

**Figure 1.** Each test covers only the steps that it runs through. The seven steps from the scan to the signed report, with those marked that a test includes. *Try:* begin with the stored volumes, as in a benchmark, and then choose the silent run. Three more steps are covered. *Simplified:* the assignment is ours. Which steps a study with readers includes depends on whether it uses the screen and the archive of the hospital.

**To remember.** Mark for each test of a system which of the seven steps it covers. The steps without a mark are the ones where the first surprise in the hospital can come from.

### Words for a release

By a **release** we mean the decision that a certain version of a system may be used for a certain purpose. The **intended use** is this purpose in one sentence: who uses the system, for which patients, and what is done with the output. A **condition** for the release names a test, a number, and the limit that this number has to reach.

The output of a **silent run** is compared later with the reports that were signed in the usual way.

**To remember.** Write the intended use before the condition. The same score can be enough for one use and too low for another, so a limit without a use has no meaning.

## 1. Conditions set in advance

**In short.** One set of answers can score 0.58 or 0.84, although nothing about the answers has changed, only the average. Who chooses the average after seeing the results can nearly always find a good one. The conditions for a release are therefore written down first. None of our sources gives numbers for them. They follow from the use, from the floor, and from the number of cases.

### The same answers, two scores

Rad-VL-JEPA is a system for chest CT that answers a separate question for each finding (Wang et al. 2026d). Its authors publish, for each of the 18 findings of CT-RATE, how often the finding occurs, the precision, and the sensitivity. These three numbers are enough to rebuild all counts and every average. The authors measured their own system on the validation set of CT-RATE, which they had already used in earlier experiments, and give no interval for these values. For the calculation this does not matter, because it compares averages of the same answers. The values are no independent proof of how good the system is.

Take the pericardial effusion. It is present in 7.44% of the volumes, and the system has a precision of 33.33% and a sensitivity of 62.39% [Wang et al. 2026d, Table 9]. Of 1,000 volumes, about 74 show the effusion. The system finds 46 of them, misses 28, and reports the effusion in 93 others where the reference has none. In the remaining 833 it correctly answers no. The F1 is twice the number of correct answers of a class, divided by the same number plus all errors. The errors are 28 + 93 = 121 for both classes. The F1 of the positive class is therefore 92 ÷ (92 + 121) = 0.43. The F1 of the negative class is 1,666 ÷ (1,666 + 121) = 0.93, because most volumes have no effusion and most of these are answered correctly. The weighted F1 joins the two, with 7.44% of the weight on the first and 92.56% on the second (see Lecture 1.3 §3). It is 0.90 .

> **Calculation.** Pericardial effusion in 1,000 volumes: Found: 1,000 × 0.0744 × 0.6239 = 46.4, missed: 74.4 − 46.4 = 28.0; False alarms: 46.4 ÷ 0.3333 − 46.4 = 92.9, correct “no”: 1,000 − 46.4 − 28.0 − 92.9 = 832.7; Positive F1: 2 × 46.4 ÷ (2 × 46.4 + 92.9 + 28.0) = 0.434; Negative F1: 2 × 832.7 ÷ (2 × 832.7 + 92.9 + 28.0) = 0.932; Weighted F1: 0.0744 × 0.434 + 0.9256 × 0.932 = 0.895; Accuracy: 0.0464 + 0.8327 = 0.879

Now suppose that a second system never writes “pericardial effusion”. It is useless for this finding, and its positive F1 is 0. Its weighted F1 is still 0.89, and its share of correct answers even rises, from 87.9 to 92.6% . Two of the three numbers do not notice that a finding has disappeared, or welcome it.

> **Calculation.** The effusion is never written: Found 0, missed 74.4, false alarms 0, correct “no” 925.6; Positive F1: 0; Negative F1: 2 × 925.6 ÷ (2 × 925.6 + 74.4) = 0.961; Weighted F1: 0.9256 × 0.961 = 0.890; Accuracy: 0.926

The same holds for the mean over all 18 findings. Figure 2 shows each of them. The macro F1 is 0.58 [Wang et al. 2026d, Table 9], and the weighted F1, which the paper does not give, is 0.84 by our calculation. If the six rarest findings are never written, the macro F1 falls to 0.42 and the weighted F1 to 0.83 .

> **Calculation.** Means over 18 findings: All findings: positive F1 0.582, weighted F1 0.841, accuracy 0.834; The six rarest never written: 0.417, 0.829, 0.839; Change: −0.165, −0.012, +0.005

| Findings that are never written   | Macro F1 | Weighted F1 | Accuracy |
|:----------------------------------|---------:|------------:|---------:|
| none                              |     0.58 |        0.84 |     0.83 |
| the rarest (pericardial effusion) |     0.56 |        0.84 |     0.84 |
| the three rarest                  |     0.51 |        0.84 |     0.84 |
| the six rarest                    |     0.42 |        0.83 |     0.84 |
| all 18                            |        0 |        0.73 |     0.81 |

**Figure 2.** The average decides whether a lost finding is noticed. Each row is a finding, from rare to frequent, on wide screens with the share of volumes that show it. The last row is the mean. *Try:* let the six rarest findings disappear. The mean of the positive F1 falls by 0.17, and the weighted F1 by 0.01. *Simplified:* we rebuilt the counts from a published table of Rad-VL-JEPA, rounded to two decimals. It concerns answers to direct questions, not written reports, on the validation set of CT-RATE, counted per volume and measured by the authors. About scores of related experiments on these volumes [Wang et al. 2026d, C.2 Evidence Acquisition Across Query Model Sizes] the authors write that they are “single-seed, pre-editor results on the previously explored validation cohort”. They are no result of an independent test.

A system with “F1 = 0.84” would pass a condition that asks only for “an F1 of at least 0.80”, even after it had lost six findings. This is why a condition has to name the average, and why it is fixed before the results are known.

**To remember.** Write the condition with the full name of the score and its average. For rare findings, add a condition for each finding of its own, since no mean over 18 findings protects a single one.

#### The weighted F1 of a finding that is never written (research level)

Let $\pi$ be the share of the scans that show the finding. A system that never writes it has no true and no false positives. Its false negatives are the share $\pi$, and its true negatives $1 - \pi$. The positive F1 is 0, and the negative F1 is $2(1-\pi)/(2-\pi)$. With the weight $1 - \pi$ the weighted F1 becomes (our derivation)

$$
\text{weighted F1} = \frac{2(1-\pi)^2}{2-\pi} \approx 1 - \tfrac{3}{2}\pi \quad \text{for small } \pi.
$$

For $\pi = 0.0744$ the formula gives 0.890, as counted above, and for a finding in 1% of the scans 0.985. The rarer a finding is, the better a system looks that has forgotten it. A second formula of this section concerns the number of cases. For a sensitivity $s$ that should be known to within $\pm h$, about $n = 1.96^2 s(1-s)/h^2$ positive cases are needed, and $n/\pi$ scans. Half the width needs four times as many scans, and half the frequency twice as many.

**To remember.** The score of silence is $1 - 1.5\pi$. Compare every weighted F1 of a rare finding with this value.

### Why the order matters

A test after which the limit is chosen has no limit. This is rarely bad intention. A team has several scores, several labellers, and several versions of its model. After the results are in, each choice has a plausible reason, and the reasons tend to agree with the version that the team likes.

Three papers support the rule from different sides. A review of systems for CT and other volumes asks, for the comparison of a general system with specialised ones, for criteria that are fixed in advance and fit the intended use and the clinical risk [Ye et al. 2026, Section 5.4 Cross-Task Evaluation and Validation]. In a study of language models with fewer bits, the authors conclude that margins have to be declared before the test [Rasmussen and Qin 2026, Implications for Evaluation Practice] if someone wants to claim that the smaller model is safe to use. The team of CARE, a system that recognises diseases on CT, followed such a rule for one part of its work. It simulated a worklist in which patients with a low score wait longer. The threshold was chosen on earlier data so that at most 5% of the patients with the disease would be placed in the slow queue [Zhuang et al. 2026, Section 2.4 Prospective validation, ‘CARE supports the workload-aware three-tier worklist…], and it was applied to the new patients without adjustment [Zhuang et al. 2026, Section 2.4 Prospective validation, ‘CARE supports the workload-aware three-tier worklist…].

**To remember.** Store the conditions with a date and a name before the final test is run. A changed condition is allowed, but then it needs new scans.

### How to find a number

In the publications collected for this series we found no limits for the release of a report generator on chest CT. The limits in this lecture are ours and serve as examples. The way to find them can be used elsewhere. It has three steps.

1.  **From the use.** Ask what happens after an error. If a radiologist reads the whole scan and only then looks at the draft, we expect that a missing finding does less harm than if the draft is read first. If the output only sorts the worklist, a missed finding means that a patient waits. The use decides which findings receive a condition of their own, and this judgement belongs to the radiologists and not to a paper on models.
2.  **From the floor.** Find out what a system scores that knows nothing about the patient, for example with exchanged scans (see Lecture 4.4 §6). A limit has to lie clearly above this value. Otherwise a system that repeats a usual report would pass.
3.  **From the uncertainty.** A measured value has an interval. The condition should hold for its lower end, so that a lucky sample seldom passes. This step decides how many cases are needed.

The third step often shows that a wish cannot be tested.

**How many cases does the rare finding need?** The hospital demands that the lower end of the 95% interval of the sensitivity for pericardial effusion lies at 50% or more. If the finding is as frequent as in CT-RATE, its 400 test scans contain about 30 effusions . Suppose that the system finds about 62%, like Rad-VL-JEPA. With 30 cases the interval reaches 17 points to either side, from about 45 to 79% . The system would fail, although it may well be good enough. It would pass only if it found 21 of the 30 .

> **Calculation.** Effusions in the test set: 400 × 0.0744 = 29.8

> **Calculation.** Interval of a sensitivity of 62% with 30 cases: 1.96 × √(0.62 × 0.38 ÷ 30) = 0.174; 0.62 ± 0.174 = 0.45 to 0.79

> **Calculation.** Smallest number of 30 that passes a lower limit of 50%: 20 of 30: 0.667 − 1.96 × √(0.667 × 0.333 ÷ 30) = 0.498; 21 of 30: 0.700 − 1.96 × √(0.700 × 0.300 ÷ 30) = 0.536; Wilson’s formula, more exact for few cases, gives 0.488 and 0.521 and the same number

For an interval of 10 points to either side, about 91 effusions are needed, and therefore about 1,220 scans . This number answers how precisely the sensitivity is known, and not how probable it is that the system passes. A system with a true sensitivity of 62% passes the limit of 50% with a probability of 24% if there are 30 effusions, and of 66% if there are 91. For a probability of 80% it needs about 135 . With the 400 test scans, only a clearly better system would pass this limit reliably, for example one with a sensitivity of 80%. Several conditions together are harder to meet. If a system passes each of ten independent limits with a probability of 94%, it passes all ten in only about half of the tests .

> **Calculation.** Scans for an interval of ± 10 points: Cases: 0.62 × 0.38 × 1.96² ÷ 0.10² = 90.5, so 91; Scans at 7.44%: 91 ÷ 0.0744 = 1,223

> **Calculation.** Chance to reach a lower limit of 50%, binomial distribution, independent cases: 30 cases, true sensitivity 62%: at least 21 found, 24%; 91 cases, true sensitivity 62%: at least 55 found, 66%; 30 cases, true sensitivity 80%: at least 21 found, 94%; From 135 cases on, a system with 62% always has a chance of at least 80%; 135 ÷ 0.0744 = 1,815 scans

> **Calculation.** Ten independent limits: 0.94¹⁰ = 0.54

Three ways lead out. The hospital can collect more scans, for example in a silent run (§5). It can search its archive for reports with the finding, which gives cases for the sensitivity but says nothing about the precision, because the share of effusions is then artificial. Or it can leave this finding out of the test, state openly that the system was not tested for it, and tell its radiologists.

**To remember.** Count the positive cases of a finding before you set a limit for it. With about 30 cases, a sensitivity is known to within roughly 17 points, and with about 90 to within 10. Then calculate how probable it is that a system as good as you expect would pass, for this finding and for all conditions together. If this probability is low, a failed test says little about the system.

## 2. Tests of findings and of dependence on the image

**In short.** Before radiologists see any draft, the reports are tested on stored scans. The list has seven rows. The rows on findings, sides, and exchanged scans come from earlier lectures. New here is that all but the row on groups have a limit, and that the decision has to be the same with two labellers, the programs that read the findings from a report.

### The list

Lecture 4.4 §7 lists what a small group should report during development. A release uses most of the same measurements and adds a limit to all but one, the comparison of groups. The limits in the last column are examples of ours for the constructed hospital. They have to be discussed with its radiologists, and we found no study that supports the numbers.

| Test                       | Error that it guards against                                                              | Example of a condition                                                                                                                                                                       |
|:---------------------------|:------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1\. Complete runs          | a scan without a draft, or a draft for the wrong series                                   | at least 95% of the 400 test scans give a draft of the right series, and all others give a visible message. In the other rows, the findings of a scan without a draft count as missed        |
| 2\. Findings one by one    | a finding that is hardly ever written (see Lecture 3.3 §3), or one that is often invented | for each finding on a chosen list, sensitivity with the lower end of the interval at 50% or more, and false alarms in at most 10% of the scans without the finding, by the upper end         |
| 3\. A second labeller      | a result that belongs to the program that reads the reports                               | rows 2 and 5 pass with both, for the same findings and with the same rule for uncertain statements                                                                                           |
| 4\. Side, size, and denial | errors that no label contains (see Lecture 4.4 §3)                                        | no wrong side in 100 drafts that name a side and are compared by hand. Omitted sides, sizes, and denials are counted and need limits of their own                                            |
| 5\. Exchanged scans        | a usual report for everyone (see Lecture 4.4 §6)                                          | the macro F1 falls by at least 0.10, lower end of the interval                                                                                                                               |
| 6\. Groups                 | a system that fails for some patients                                                     | sensitivity by sex, age, and scanner is reported with intervals and numbers of cases. A gap whose interval excludes zero is explained, and a group with too few cases is named as not tested |
| 7\. Later scans            | a hospital that has changed since the training                                            | rows 1 to 5 repeated on scans of the last months                                                                                                                                             |

“Lower end” and “upper end” mean those of the two-sided 95% interval, with the patient as the unit. For the shares in row 2 it is calculated with Wilson’s formula, which is more exact for few cases and for shares near 0 or 100%. For the F1 in row 5 it comes from the bootstrap over patients (see Lecture 1.3 §4).

Row 2 needs both limits. A system that writes “pericardial effusion” in every report has a sensitivity of 100%, and only the limit for false alarms rejects it. In the test set, about 370 scans have no effusion, and we assume that each comes from another patient. At most 25 of them may show a false alarm, a measured share of 6.8% . A system whose true share is 7% passes in only about 48% of such tests, and one with 10% in about 2%. The simpler formula of §1 would let 27 pass, and the two chances would be 64 and 5% . The hospital therefore writes the formula into the condition before the test, since the choice alone can decide whether a system passes. For a rare finding, even 10% are many: in the calculation of §1, two of three reported effusions were false. The radiologists therefore have to say how many false alarms they accept for each finding.

> **Calculation.** Largest number of false alarms that passes, by Wilson’s formula: Scans without the finding: 400 − 30 = 370; 25 of 370, 6.8%: upper end 9.8%; 26 of 370, 7.0%: upper end 10.1%

> **Calculation.** Chance to stay below 10% by the upper end, binomial distribution, 370 scans: Wilson, at most 25: true share 7%: 48%, true share 10%: 2%; Simple formula, at most 27: true share 7%: 64%, true share 10%: 5%

Row 1 separates two questions, how often the system gives a draft and whether the draft is right. If every scan led to an error message, nothing would be hidden, but the system would be useless. If scans without a draft were left out of the sensitivity, a system could improve it by failing on difficult scans. Their findings therefore count as missed. From the share of false alarms in row 2 they are left out, so that they do not count as correct. This share can still look better than it is if the drafts fail on difficult scans, and row 1 only limits how many are missing.

Row 4 looks strict and is weaker than it seems. If 100 drafts contain no wrong side, the true rate can still be close to 3% . With 100 drafts a day that name a side, this would be up to three wrong sides each day. The row can also reject a good system: one with a wrong side in 1 of 100 drafts fails in 63% of such tests . Only drafts that name a side count here. If there were only 12 of them, a rate of up to 22% would still be possible .

> **Calculation.** No error in 100 drafts: Largest rate r with (1 − r)¹⁰⁰ = 0.05; r = 1 − 0.05^(1 ÷ 100) = 0.030

> **Calculation.** A true rate of 1% in 100 drafts: At least one wrong side: 1 − 0.99¹⁰⁰ = 0.63

> **Calculation.** No error in 12 drafts: 1 − 0.05^(1 ÷ 12) = 0.22

**To remember.** “No error found” is a statement about the number of drafts that were read. Without this number it cannot be used as a condition: 100 drafts without an error exclude only rates above about 3%.

### Two labellers

A finding is counted when a program extracts it from the report. The program and its list of findings therefore take part in every score. Two tests of one public model on CT-RATE, NV-Reason-CT, show that even the same name of a score can stand for different things.

The team of FORA extracted the findings of the generated and the original reports with a language model and a list of 1,028 findings [Er et al. 2026, Section 4.11 Evaluation of report generation]. The recall is a mean over those with at least 10 positive references [Er et al. 2026, Section 4.11 Evaluation of report generation]. In this test NV-Reason-CT had a macro recall of 23.3%, below the 27.7% of FORA itself [Er et al. 2026, Section 2.4 Concept-guided generation improves CT report completeness]. The team of ULTRA used the 18 labels of CT-RATE (Yu et al. 2026). Here the same model had a recall of 59.3% and a macro F1 of 0.627 [Yu et al. 2026, Table 8], the highest F1 in the table. ULTRA had an F1 of 0.602 and a higher recall, 62.1% [Yu et al. 2026, Table 8].

Neither test is wrong, but 23.3% and 59.3% are not two measurements of the same quantity. Both are called macro recall. The two tests differ in several ways at once.

|                                | Test by the team of FORA                                                                                                                                                                                                                                                                                          | Test by the team of ULTRA                                                                                                 |
|:-------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------|
| Findings in the mean           | those of a list of 1,028 with at least 10 positive references                                                                                                                                                                                                                                                     | the 18 of CT-RATE                                                                                                         |
| Part of the report             | only the section with the findings [Er et al. 2026, Section 4.11 Evaluation of report generation]                                                                                                                                                                                                                 | the findings and the impression, which is the summary at the end [Yu et al. 2026, F.1 Setup, ‘Data and Targets’]          |
| Program that reads the reports | a language model                                                                                                                                                                                                                                                                                                  | RadBERT [Yu et al. 2026, F.1 Setup, ‘Metrics’]                                                                            |
| Uncertain findings             | count as present [Er et al. 2026, Section 4.11 Evaluation of report generation]                                                                                                                                                                                                                                   | we found no statement                                                                                                     |
| Volumes                        | we found no number for the test of reports                                                                                                                                                                                                                                                                        | 3,039 [Yu et al. 2026, Section 4.2 Metrics] of the validation set, from 1,564 scans [Yu et al. 2026, A.2 Evaluation Data] |
| Trained on CT-RATE             | NV-Reason-CT [Er et al. 2026, Section 2.4 Concept-guided generation improves CT report completeness]. FORA learned from scans of the same hospital network, without the patients of the validation set [Er et al. 2026, Section 2.2 Recognition performance exceeds existing CT models in every examination type] | NV-Reason-CT and ULTRA [Yu et al. 2026, Section 4.1 Training and Evaluation Datasets]                                     |

We therefore cannot say what causes the gap, and the two values must not be compared. A comparison holds only within one test, such as 23.3 with 27.7%, or 59.3 with 62.1%. Each team also had its own system in its table.

For a release, the two tests answer different questions. One asks whether the 18 findings are named, and the other whether the report covers what else may be on a scan.

**Two labellers for the hospital.** The first labeller is RadBERT with the 18 labels, because its values can be compared with papers (see Lecture 4.4 §3). The second is a language model. For rows 2 and 5 it reads the same findings as RadBERT, with the same rule for uncertain statements, because otherwise a difference could come from the list. In a separate run it receives a longer list written by the radiologists of the hospital, which shows what the 18 labels leave out. If a new version of the report generator is better by the first and worse by the second, it is not released until someone has read the reports on which the two disagree.

**To remember.** Choose two labellers that fail in different ways, for example a fixed classifier and a language model. Let both read the same findings. If they lead to different decisions, read the reports. A mean of the two would hide the reason.

### Dependence on the image

In a comparison of nine variants of encoders on CT-RATE, reports for the scan of another patient still reached an F1 of the findings of 0.28 on average, against 0.42 with the right scan. The findings are read from the reports by RadBERT [Liang et al. 2026b, C.2 Implementation details], and the paper does not name the average behind this F1. The judge GREEN hardly changed, with 0.29 against 0.31. For the weakest variant the F1 was 0.31 in both cases (see Lecture 4.4 §6). A release condition that asks only for an F1 above 0.30 would therefore have accepted a system whose F1 was no higher for the right scan than for a wrong one.

Row 5 of the list asks for the difference and not for the value. The exchanged scan is the cheapest test of this kind, since the system runs a second time with the scans in another order. Everything that is calculated from the scan, such as visual tokens, outlines, and the output of classifiers, has to come from the exchanged scan. Other data of the patient, such as the reason for the examination, stay with the reference. Tests that edit a single scan say more, namely whether the finding changes when its place in the image is changed (see Lecture 2.3 §4). They need outlines of the findings and a careful control. We would use them during development, and the exchanged scan for each release.

**To remember.** Repeat the test with exchanged scans for each version that is to be released. It needs no new labels, and it is the row that is made for a fluent system that does not look at the scan.

### Scans from later months

The 400 test scans come from the same collection as the training. Patients, scanners, and habits of reporting change afterwards. CARE offers a measured example (Zhuang et al. 2026). With all parameters fixed, the system was applied to new patients of one of its hospitals. For the chest, the mean AUROC over the shared tasks was 0.032 lower than in the internal test, with an interval from 0.054 to 0.004 lower [Zhuang et al. 2026, Table 36]. For pneumonia, an infection of the lung, it was 0.068 lower [Zhuang et al. 2026, Table 36], and for lung cancer nearly the same [Zhuang et al. 2026, Table 36].

The paper does not separate the reasons. The two groups differ in time and also in how the patients were selected. The size of the fall cannot be carried over to another hospital, where the selection may not change. It shows that a value from the internal test can be too high for later patients.

**To remember.** Keep the final test on your own scans, and add scans that are newer than everything used in the training. If the two results differ, the newer scans are closer to the patients whom the system will meet.

## 3. The model that runs

**In short.** To save memory or time, a model is often stored with fewer bits or moved to another server. Its answers then change, sometimes by little and sometimes by much. The studies of this section concern language models that work with text. We found none on a report generator for CT. A version with fewer bits is therefore a new model that has to pass the conditions again.

### What belongs to the version

The weights of a model alone do not determine its report. The result also depends on the number format of the weights, on the program that runs the model, on the rule by which the next word is chosen, on the largest length of a report, on the instruction, and on the preparation of the scan. We call all of this together the **version**. The conditions of §1 hold for one version.

Even a change that seems technical can be measured. The team of CheapCT generated reports with its models on another server program, vLLM. One setting, the penalty for repeated words, had to be made equal before the results agreed closely. Even then the F1 of the findings, the same score as in §2, shifted by about 0.01, and the order of the encoders stayed the same [Liang et al. 2026b, C.2 Implementation details]. This is one observation by one team, given without an interval. On another model or server the shift may be smaller or larger.

**To remember.** Give each complete version a name that contains the weights, the number format, the program and its release, and all settings. Test under this name, and run nothing else.

### Fewer bits

The weights are usually stored with 16 bits for each number. With 8 or 4 bits the model needs less memory, because each number is rounded to one of 256 or 16 levels that a small group of numbers shares. The rounding is often adjusted with a small set of example texts, the calibration data. Lecture 2.4 §5 calculates what this saves. Here the question is what it costs in the answers.

Four studies are useful. All of them were made with text and without images. A fifth paper in our collection stores networks that outline structures in 3D scans with 8 bits and reports almost no loss [Qu et al. 2025, Abstract]. Such networks write no text, so nothing follows from it for reports.

| Study                                                                                            | Tested                                                                                                               | Result                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | What it shows                                                                               |
|:-------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------|
| Twagirayezu and Mitra (Twagirayezu and Mitra 2026)                                               | five language models with 7 to 8 billion parameters, 8 and 4 bits, medical questions                                 | multiple choice in 8 bits: at most 1.9% worse. In 4 bits the same model lost 19.7% [Twagirayezu and Mitra 2026, Table 1]. On the same test, one of the four others lost nothing [Twagirayezu and Mitra 2026, Table 1], and three lost 1.7 to 11.2% [Twagirayezu and Mitra 2026, Table 1]                                                                                                                                                                                                           | the loss depends on the model and on the task                                               |
| Rasmussen and Qin (Rasmussen and Qin 2026)                                                       | three variants of one model with 7 billion parameters, 2,000 sentences from abstracts to be sorted into five classes | in 8 bits at most 1.1 percentage points [Rasmussen and Qin 2026, Abstract] for two variants, mostly upwards, and up to 4.2 points upwards [Rasmussen and Qin 2026, Quantization Stability] for the third                                                                                                                                                                                                                                                                                           | the authors ask for margins declared in advance                                             |
| A study of reasons beside answers (When Quantization Preserves Accuracy but Not Evidence: Expla) | four models with 7 to 8 billion parameters, 4 bits for weights, activations, and cache                               | on one of three tests the mean accuracy rose from 31.80 to 36.80% [When Quantization Preserves Accuracy but Not Evidence: Expla, Section 6.1 Answer Preservation and Rationale Reconstruction], while the share of answers with a reason that supports them fell from 90.40 to 56.54%. With the authors’ own method, also in 4 bits, the values were 31.54 and 88.47% [When Quantization Preserves Accuracy but Not Evidence: Expla, Section 6.1 Answer Preservation and Rationale Reconstruction] | accuracy can rise while the text gets worse, and the loss depends on the method of rounding |
| Llama 3 (Grattafiori et al. 2024)                                                                | one model with 405 billion parameters, 8 bits                                                                        | single answers were damaged although the scores were good [Grattafiori et al. 2024, Section 6.2 FP8 Quantization], until the authors limited the scale                                                                                                                                                                                                                                                                                                                                             | read answers, not only scores                                                               |

The changes of the first study are relative. “19.7% worse” means that the share of correct answers fell from 21.3 to 17.1%.

**To remember.** Ask whether a loss is given relative to the old value or in percentage points. A relative loss of a fifth can be four points if the model answered few questions correctly in the first place.

### Losses, gains, and their causes

The study by Twagirayezu and Mitra deserves a closer look, because it is easy to quote in either direction. On open questions about health, one model with 4 bits fell by 23.0% [Twagirayezu and Mitra 2026, Table 1], from 0.494 to 0.380. Another one seemed to improve by 9.3%. In this test each model judged its own answers, and the authors suspect an effect of this judge and no real improvement [Twagirayezu and Mitra 2026, INT4 GPTQ Degradation Is Model-Dependent, Not Universal]. If the judge is compressed together with the model, a change of the score cannot be assigned to either of them.

The choice of the example texts matters as well. The five models were compressed a second time, with medical questions in place of general texts. The model that had lost 19.7% gained 10.3% on the same test [Twagirayezu and Mitra 2026, Table 3]. Another one fell on a different test from 53.3 to 26.9% [Twagirayezu and Mitra 2026, Table 3], where the version made with general texts had kept 53.1%.

The authors call 8 bits safe. Their own table is less clear. On 19 questions about emergencies, one model lost 9.4% with 8 bits and 26.8% with 4 bits [Twagirayezu and Mitra 2026, Table 1]. The interval of its score with 16 bits runs from 0.09 to 0.49. It describes this one score and not the difference between two versions that answered the same 19 questions, so it proves neither a loss nor its absence. The authors themselves call the result a preliminary signal [Twagirayezu and Mitra 2026, HealthBench: Open-Ended Generation and Risk Stratification].

**To remember.** A mean over many questions says little about the rare and urgent ones. After a change of the number format, look at the urgent findings separately, and count how many cases there are.

### What follows for reports on CT

We searched the publications of this series for a report generator on CT that was tested with 8 or 4 bits and found none. What fewer bits do to a side, a size, or a rare finding is therefore unknown.

**The hospital considers 4 bits.** It repeats rows 1 to 5 of the list in §2 with the new version. For this comparison it uses its 400 validation scans (see Lecture 5.1 §1), because the final test is kept for the version that is chosen. Both versions see the same patients, so only the scans count on which they differ. Suppose that among the 30 pericardial effusions the smaller version loses three and gains one. The sensitivity falls by 7 points, and the interval of this difference reaches from a loss of 20 points to a gain of 6 . If the condition allows a loss of 5 points, the test has not shown that the smaller version is good enough. It has not shown the opposite either. With 30 cases, even an equal version can hardly meet this limit: one loss and one gain already give an interval of 9 points to either side. If no answer changes, the formula gives a width of zero, although 30 cases without a loss cannot exclude a true loss of up to about 10% .

> **Calculation.** Paired difference with 30 effusions: Lost 3, gained 1: (1 − 3) ÷ 30 = −0.067; Standard error: √(3 + 1 − (3 − 1)² ÷ 30) ÷ 30 = 0.066; −0.067 ± 1.96 × 0.066 = −0.195 to 0.062

> **Calculation.** Small samples of 30 cases: One loss and one gain: 1.96 × √2 ÷ 30 = 0.09; No loss among 30: 1 − 0.05^(1 ÷ 30) = 0.095

“No significant difference” is therefore no proof that two versions are equal. The condition has to state the largest loss that would be accepted, and the whole interval must lie above it.

**To remember.** Choose the number format before the final test and test only this version. If a later change is needed, state in advance which loss you accept, and compare both versions on the same scans.

## 4. Readers

**In short.** In four studies radiologists worked with and without the help of a system for CT, and one of the four papers contains two experiments. The help usually shortened the work, and the results were often better. The makers of the systems ran all of these studies. None of them observed routine reporting, and none measured harm or benefit to patients.

### How such a study is built

The same radiologists read the same cases with and without the system. This is a crossover design: every reader is compared with himself or herself, so differences in skill between readers cancel. Since several readers read several cases, such a study is also called an MRMC study. Two dangers belong to the design.

- **Memory.** Who sees a case for the second time may remember it. The two readings are therefore separated by a washout period, a pause of some weeks.
- **Practice.** Readers become faster with the task and with the screen. If everyone begins without the system, practice and help cannot be separated. The order has to differ between readers or between cases, best by chance.

**To remember.** Check a design against both dangers separately. A pause protects against memory and not against practice. Against practice, the order has to be balanced.

### The studies

| Study                                | Read by                                                                                                                            | Cases                                                                                                                                                 | Order and pause                                                                                                                                         | Without and with help                                                                                                                                                                                    |
|:-------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Astra, drafting (Wang et al. 2026b)  | four radiologists for each region, six in all [Wang et al. 2026b, Section 4.6 Human–AI collaboration study]                        | 40 chest and 40 abdominal scans [Wang et al. 2026b, Section 4.6 Human–AI collaboration study]                                                         | half of the scans with help first, then reversed, two weeks [Wang et al. 2026b, Section 4.6 Human–AI collaboration study]                               | chest: mean of 379.5 and 271.5 s for juniors, 539 and 373 s for more experienced readers [Wang et al. 2026b, Section 2.5 Astra improves clinical efficiency and diagnostic quality in human–AI collabo…] |
| CARE, drafting (Zhuang et al. 2026)  | four radiologists                                                                                                                  | 20 scans of the public collection FLARE25 [Zhuang et al. 2026, Section 2.3 Vision–language tasks, ‘Report generation’], chest and abdomen             | two periods, two weeks [Zhuang et al. 2026, Section 4.4 Downstream Tasks, ‘Vision–language tasks’], the order of the readers is not stated              | median of 224 and 158 s [Zhuang et al. 2026, Section 2.3 Vision–language tasks, ‘Report generation’]                                                                                                     |
| CARE, reading (Zhuang et al. 2026)   | 12 radiologists [Zhuang et al. 2026, Section 2.5 Crossover RCT: human–AI interaction evaluation]                                   | 310 scans of head, chest, and abdomen, 102 of them of the chest                                                                                       | order by chance, four weeks                                                                                                                             | accuracy 78.3 and 91.5%, median of 27 and 18 s                                                                                                                                                           |
| ACTOR (Qian et al. 2026 (ACTOR))     | three radiologists [Qian et al. 2026 (ACTOR), Section 5.4 Ablation Study]                                                          | 100 cases with questions on chest CT, from the validation set of the authors’ own benchmark                                                           | first alone, then with help, at least one day [Qian et al. 2026 (ACTOR), E.1 Protocol]                                                                  | accuracy 68.8 and 76.0%, 4.2 and 2.8 minutes [Qian et al. 2026 (ACTOR), E.2 Metrics]                                                                                                                     |
| NV-Reason-CT (Myronenko et al. 2026) | two radiologists [Myronenko et al. 2026, Section 5.5 Subjective Evaluation with Expert Radiologists, ‘Participants and Materials’] | five chest and five abdominal scans [Myronenko et al. 2026, Section 5.5 Subjective Evaluation with Expert Radiologists, ‘Participants and Materials’] | first alone, then the same scan with help after a short distraction [Myronenko et al. 2026, Section 5.5 Subjective Evaluation with Expert Radiologists] | mean of 26.25 and 13.13 minutes, as reported by the readers [Myronenko et al. 2026, Section 5.5 Subjective Evaluation with Expert Radiologists, ‘Time & Efficiency’]                                     |

The last two studies let everyone begin without help. In the last one the reader had seen the scan shortly before, so the second time contains the review and the correction of a finished text, and no first reading of the scan. The halved time cannot be assigned to the system. The paper itself calls the result preliminary and says that accuracy and safety need a separate evaluation [Myronenko et al. 2026, Section 5.5 Subjective Evaluation with Expert Radiologists, ‘Trust & Confidence’]. In ACTOR’s study, practice and memory may explain a part of the gain, because the pause could be as short as one day. The system alone answered 71.4% of the closed questions in 0.4 minutes [Qian et al. 2026 (ACTOR), Section 5.4 Ablation Study], more than the radiologists alone and fewer than both together. The authors call their results preliminary [Qian et al. 2026 (ACTOR), Section 5.5 Radiologist Collaboration Study]. The paper also describes the reading without help in two ways, as work at the usual archive screen [Qian et al. 2026 (ACTOR), Section 5.5 Radiologist Collaboration Study] and as work with prepared key images in a document [Qian et al. 2026 (ACTOR), E.1 Protocol].

**To remember.** Read three things before the result of such a study: who ran it, in which order the readers worked, and how long the pause was. If all readers began without help, practice may explain a part of the gain.

### Drafts of reports

Astra’s study is the one that comes closest to the subject of this series, since real chest scans, from an institution outside the training data [Wang et al. 2026b, Section 2.5 Astra improves clinical efficiency and diagnostic quality in human–AI collabo…], were reported with drafts, in a balanced order. The drafts saved 28 to 31% of the time. In the abdomen the gain was 16.1 and 6.1% [Wang et al. 2026b, Section 2.5 Astra improves clinical efficiency and diagnostic quality in human–AI collabo…]. The authors explain this by the time that was needed to check additional findings [Wang et al. 2026b, Section 2.5 Astra improves clinical efficiency and diagnostic quality in human–AI collabo…]. The two regions differ in much else, so this remains an explanation and no result. A senior radiologist who did not know the condition scored the chest reports, and those written with help were more complete and more accurate. One such judge for each region is few.

In CARE’s experiment with drafts, the scans came from FLARE25, which the paper lists for its reports as a collection of chest and abdomen and as internal [Zhuang et al. 2026, Table 31]. Only the external collections were kept for testing alone [Zhuang et al. 2026, Extended Data]. We infer that the report generator had learned from other scans of FLARE25, unlike Astra, which was tried at an outside institution. How many of the 20 showed the chest is not said. Three further radiologists compared the reports in pairs, without knowing which one had been written with help, and preferred that one in 162 of 240 judgements [Zhuang et al. 2026, Section 2.3 Vision–language tasks, ‘Report generation’]. The authors speak of first evidence that the idea works [Zhuang et al. 2026, Section 2.3 Vision–language tasks, ‘Report generation’].

**To remember.** Drafts for chest CT saved about three tenths of the time in one balanced study with four readers and 40 scans, run by the makers. This is a good reason for a trial of your own and no value to plan a department with.

### Correct and wrong help

CARE’s larger experiment is the strongest in design. It was a registered trial, and the order of help was drawn at random [Zhuang et al. 2026, Section 2.5 Crossover RCT: human–AI interaction evaluation], with a pause of four weeks. The scans came from one hospital. Each reader saw all 310 scans twice, which gives 3,720 pairs of readings . The help consisted of scores for diseases and maps of the relevant places [Zhuang et al. 2026, Section 2.5 Crossover RCT: human–AI interaction evaluation]. It contained no draft of a report.

> **Calculation.** Pairs of readings: 12 readers × 310 scans = 3,720

The share of correct diagnoses rose from 78.3 to 91.5% [Zhuang et al. 2026, Table 45], and for the chest from 74.1 to 91.7% [Zhuang et al. 2026, Table 45]. The median time fell from 27 to 18 s [Zhuang et al. 2026, Table 47]. For the chest alone it fell from 25 to 18 s, and this gain is not certain [Zhuang et al. 2026, Table 47]: the interval of the ratio of the times runs from 0.68 to 1.12 and includes no change.

In 288 of the 3,720 readings with help the prediction was wrong. This is the most useful part of the experiment, because it shows how the readers decided when the hint was wrong.

| Final diagnosis when the prediction was wrong |                               All regions |      Chest |
|:----------------------------------------------|------------------------------------------:|-----------:|
| correct in spite of it                        | 255 of 288 [Zhuang et al. 2026, Table 51] | 105 of 120 |
| the same as the wrong prediction              |  11 of 288 [Zhuang et al. 2026, Table 51] |   2 of 120 |
| wrong in another way                          |  22 of 288 [Zhuang et al. 2026, Table 51] |  13 of 120 |

The readers rarely followed a wrong hint in this setting. On the same scans without help, they were right in 202 of 288 readings, against 255 with help . This shows only that the readers were not worse with help than without it on these scans as a whole. It does not show that a wrong hint is harmless or even useful. The authors themselves warn that errors of the model can still influence the decisions of readers [Zhuang et al. 2026, Section 3 Discussion], because the readers’ results remained linked to whether the model was right. The paper gives no reason for the gain, and there are no readings of these scans with a correct hint with which it could be compared. The scans are also few: the 288 readings belong to 24 scans, ten of them of the chest, each read by 12 radiologists .

> **Calculation.** Readings without help on the scans with a wrong prediction: Wrong with help: 11 + 22 = 33; Of these, wrong without help as well: 26, so 33 − 26 = 7 were right without help; Right both times: 195; Right without help: 195 + 7 = 202

> **Calculation.** Scans with a wrong prediction: 288 ÷ 12 = 24; Chest: 120 ÷ 12 = 10

The fear behind such experiments is called automation bias, the habit of accepting the output of a machine without a check. Four features of the experiment limit what follows for drafts.

- **One question.** Readers chose one diagnosis for each scan, and scans with more than one of the listed diseases were excluded [Zhuang et al. 2026, Section 4.6 Crossover RCT, ‘Case selection and task definitions’]. A report has to mention everything.
- **Another kind of help.** A score can be ignored. A draft contains finished sentences, and what it leaves out is not visible in it (see Lecture 3.3 §1).
- **The model alone.** Over all regions, the model was correct for 92.3% of the scans [Zhuang et al. 2026, Table 52], slightly more often than the readers with its help. For the chest the order was reversed, with 90.2% [Zhuang et al. 2026, Table 48] for the model and 91.7% for the readers. We found no test of either difference in the paper. The experiment therefore leaves open whether readers with help are better than the model alone.
- **The readers.** They worked in the hospital from which the scans came, and the list of the authors’ contributions names eleven of them [Zhuang et al. 2026, Author contributions]. They could not be kept from knowing when they had help.

**To remember.** The diagnosis of twelve radiologists agreed with a wrong score in 11 of 288 readings of 24 scans. Do not carry this number over to drafts of reports. For them, count in your own trial how often an omission or a wrong side of the draft remains in the signed report.

### What the studies leave open

We searched the publications of this series for studies with readers, for crossover designs, for the time of radiologists, and for trials in routine work. For systems that read or report CT, we found the following.

- **No effect on patients.** No study reports whether a disease was treated earlier, whether an examination was avoided, or whether someone was harmed. CARE’s authors write that trials of this kind are still needed [Zhuang et al. 2026, Section 3 Discussion].
- **No routine work.** All readings took place as experiments. CARE’s study with new patients was prospective, but its output was hidden from the radiologists who made the diagnosis [Zhuang et al. 2026, Section 4.2 Study data and cohorts, ‘Prospective study cohorts’]. It was a silent run.
- **No independent test.** Each study was made by the team that built the system.
- **No count of omissions in drafts.** We found no number for how often a reader noticed that a finding was missing from a draft. Astra’s authors write that fewer abnormalities were missed [Wang et al. 2026b, Section 2.5 Astra improves clinical efficiency and diagnostic quality in human–AI collabo…] with drafts than without. This compares two ways of working. It does not say what happened to the omissions of the drafts themselves.

**A trial for the hospital.** After the tests on stored scans, four radiologists report 40 chest scans with and without drafts, as in Astra’s study. By chance, half of the scans have a draft in the first round, and after a pause of at least two weeks the others. The hospital chooses scans on which the draft is known to be wrong, for example with the small pericardial effusion missing, so that errors occur often enough to be counted. The readers are told that some drafts contain errors, which may make them more careful than in daily work. Two other radiologists compare the signed reports with the scan. If 20 drafts contain a planted or known error and four readers see each of them, the trial yields 80 chances to notice an error . These are fewer than 80 independent cases, because the readers judge the same drafts. The condition written down in advance compares the errors that remain in the signed reports with those in the reports written without drafts. The saved time is a second result. Since half of the drafts are known to be wrong, neither the time nor the total number of errors holds for daily work. The errors are therefore given separately for the scans with a wrong draft and for the others.

> **Calculation.** Chances to notice an error: 20 drafts × 4 readers = 80

**To remember.** Make the errors that remain in the signed report the main result of a trial, compared with reports written without drafts, and the time the second. Drafts that save time are not ready for release if, with as many wrong drafts as in daily work, they leave more omissions than work without them.

## 5. Place in the hospital, regulation, and monitoring

**In short.** Drafts have to reach the radiologist through the systems that the hospital already has, and the profile that we hold for results of such programs does not treat the text of reports. Rules for medical products apply in addition, and they change. We state what the official texts we hold say, with the date of our copy. After the start, the signed reports of the hospital can show some failures and hide others.

### The way into the hospital

A draft that appears in a separate window will be used less than one that stands beside the scan. This is our expectation and was not measured. For results of programs that analyse images, the organisation IHE, which describes how hospital systems work together, has a profile called AI Results. Our copy is revision 1.3 of 8 August 2025, published for trial implementation [Integrating the Healthcare Enterprise, Foreword]. It describes how measurements, marked places, and similar results are stored with the images in DICOM (Integrating the Healthcare Enterprise).

Two things that matter for drafts are missing in it. It does not treat the text of a report. For the way in which results enter a report, the profile changes nothing [Integrating the Healthcare Enterprise, Introduction to This Supplement 200]. The question how a radiologist confirms or rejects a result is also left out, although the authors call it important [Integrating the Healthcare Enterprise, Closed Issues 270]. They note that such answers may be critical for watching the quality of the results [Integrating the Healthcare Enterprise, Closed Issues 270]. A hospital that wants to know what happens to its drafts has to build this record itself.

The time for one draft is seldom the limit, since it can be written while the scan waits in the worklist. What counts is that the drafts keep up with the scans (see Lecture 2.4 §6). The failures count as well. If the program receives no usable series, the radiologist has to see that no draft exists. Silence could be read as a normal result.

**To remember.** Store the draft, the version that wrote it, and the signed report together from the first day. Without this triple, an error found later cannot be traced to a draft and a version.

### What the official texts say

This part describes texts and is no legal advice. Whether a certain system may be used is decided by the law of the country and by people who are trained in it. Rules change, and each date below has to be checked again before it is used.

| Text and copy                                                                                                                        | Status                                                                                                                                                           | What it says                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
|:-------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| FDA, list of devices with artificial intelligence, copy of 2 December 2026 (List of Artificial Intelligence-Enabled Medical Devices) | information on past decisions                                                                                                                                    | names devices that are authorised for marketing in the United States [List of Artificial Intelligence-Enabled Medical Devices, List of Artificial Intelligence-Enabled Medical Devices], and is not complete [List of Artificial Intelligence-Enabled Medical Devices, Contents of the AI-Enabled Medical Devices List]                                                                                                                                                                                                                                                                                          |
| FDA, plans for later changes, December 2024, copy of 3 December 2026 (Federal Register, Volume 89 Issue 233 (Wednesday, December 4)  | final guidance, not binding [Federal Register, Volume 89 Issue 233 (Wednesday, December 4, ¶1]                                                                   | a maker can describe planned changes in advance, with the method to develop, validate, and implement them and an assessment of their effect [Federal Register, Volume 89 Issue 233 (Wednesday, December 4, ¶1]                                                                                                                                                                                                                                                                                                                                                                                                   |
| FDA, life cycle of such devices, January 2025, copy of 3 December 2026 (AI-Enabled Device Software Functions)                        | draft, not for implementation [AI-Enabled Device Software Functions, Artificial Intelligence-Enabled Device Software Functions: Lifecycle Management and Marke…] | proposes what a request for authorisation should contain                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| EU, AI Act, Article 6, copy of 3 December 2026 (AI Act Service Desk - Article 6: Classification rules for hi)                        | law, not yet applied for high-risk systems (next row)                                                                                                            | two ways to count as high-risk. In the first, a system is a product under the EU laws listed in Annex I, or a safety component of such a product [AI Act Service Desk - Article 6: Classification rules for hi, Summary], and that product has to be assessed by a third party [AI Act Service Desk - Article 6: Classification rules for hi, Summary]. In the second, the system is listed in Annex III [AI Act Service Desk - Article 6: Classification rules for hi, Summary], with exceptions for systems without a significant risk [AI Act Service Desk - Article 6: Classification rules for hi, Summary] |
| EU, AI Act, Article 113, copy of 3 December 2026 (AI Act Service Desk - Article 113: Entry into force and appl)                      | law, with dates that were changed                                                                                                                                | the Act applies from 2 August 2026 [AI Act Service Desk - Article 113: Entry into force and appl, Article 113: Entry into force and application], with exceptions in both directions. Sections 1 to 3 of Chapter III, with the rules for high-risk systems, apply later: from 2 December 2027 [AI Act Service Desk - Article 113: Entry into force and appl, Article 113: Entry into force and application] for the second way, and for the first from 2 August 2028 [AI Act Service Desk - Article 113: Entry into force and appl, Article 113: Entry into force and application]                               |

FDA is the authority for medical products in the United States. In our copy of its list, the newest decision dates from 29 June 2026. We searched the names of the 1,614 devices for words such as report, draft, and language. One name contains the word “reporting”, and it concerns the thyroid. No name points to written reports on CT. Names do not show what a device does, so this search cannot prove that none exists. The FDA writes that it will look for ways to mark devices with large language models [List of Artificial Intelligence-Enabled Medical Devices, Contents of the AI-Enabled Medical Devices List].

The text on planned changes has a practical side for §3. A move to another number format, or a new training with own scans, looks like the kind of change for which such a plan is made. Our copy is only the announcement of the guidance. Whether a certain change qualifies has to be looked up in the guidance itself.

**To remember.** Note the status of a rule beside its date. A draft, a final guidance that binds nobody, and a law that applies only from a later day have different weight.

### Draft or product

Is a program that only drafts a report a medical product at all? This question decides which rules apply, and we cannot answer it. The official texts that would have to be read are not among our sources, and we say nothing about their content. For the United States this is the guidance of the FDA on software that supports clinical decisions, and for the EU the regulation on medical devices. The two lists of the AI Act, Annex I and Annex III, are missing as well. For Europe we can therefore name the two ways in which a system counts as high-risk under the Act, and not whether a certain report generator falls under one of them.

One text in our collection gives an answer, and it shows why the source matters. It is a survey by the company 5C Network, which in the same text proposes a report generator of its own design and a plan for its launch [5C Network report 2026, Section 8.3 Recommended Phased Regulatory Strategy]. It says that reports written by a machine stand in an unclear legal position [5C Network report 2026, Section 8.2 The Report Generation Regulatory Question]. The most viable way, it continues, is to offer them as decision support that is exempt from the rules for devices, as drafts for a radiologist to review [5C Network report 2026, Section 8.2 The Report Generation Regulatory Question], and it names a product as the example. Elsewhere it describes the same product as one that works on text dictated by a radiologist, without any analysis of images [5C Network report 2026, Section 5.1 Characterizing the Gap]. A generator that reads the scan is something else. The plan for the launch makes a similar distinction. Its first phase, which it calls exempt, contains only drafts made from findings that a physician has reviewed [5C Network report 2026, Section 8.3 Recommended Phased Regulatory Strategy]. Programs that detect findings follow in a second phase, for which the plan names a clearance procedure of the FDA, 510(k) [5C Network report 2026, Section 8.3 Recommended Phased Regulatory Strategy]. The sentence on drafts as decision support does not state this limit. A few pages later the way through the rules is called clear [5C Network report 2026, Section 10 Conclusion]. The two statements, that the position is unclear and that the way is clear, could be reconciled, if the first concerns the reports and the second the way that the authors propose. The text does not say so. It names no official text for either statement, and its authors have an interest in the answer.

The survey also states that no system in use writes complete reports from the scan [5C Network report 2026, Abstract]. It is from 2026 without a month. We could not confirm the statement or refute it.

**What the hospital has to look up.** Its lawyer receives five questions.

1.  Is a program that drafts reports for radiologists a medical device in our country, and does the answer change if the radiologist must confirm each sentence?
2.  Do other rules hold for a system that a hospital builds for its own use?
3.  In which class would it fall, and must a third party assess it?
4.  Which changes after the start need a new assessment, for example another number format or a new training?
5.  What must be recorded, and for how long, about drafts, versions, and errors?

The plan to sell the system to others later (see Lecture 5.1 §5) can change every answer. The hospital asks the questions for both uses.

**To remember.** Bring the date of every rule you quote, and read the original text again before a decision. “Only a draft” is a description of the use and no answer to the legal question.

### Watching the system after the start

After the start the hospital has two texts for each scan, the draft and the signed report. Comparing them costs little, since the labellers of §2 can read both.

| What to follow                                                   | What it can show                                                  | What it cannot show                                        |
|:-----------------------------------------------------------------|:------------------------------------------------------------------|:-----------------------------------------------------------|
| scans without a draft, wrong series, time until the draft exists | failures of the steps before the model                            | whether the drafts are right                               |
| findings that the radiologist added or removed, for each finding | omissions and false findings that were noticed                    | errors that neither the system nor the radiologist noticed |
| changed sides, sizes, and denials                                | errors that no label contains                                     | whether the signed version is right                        |
| share of drafts with each finding, by week and by scanner        | a sudden change after a new scanner, a new protocol, or an update | its reason, which may lie in the patients                  |
| share of drafts signed without a change                          | whether the drafts are used                                       | whether they were checked                                  |

The last row can be read in two ways. A high share may mean that the drafts are good or that nobody corrects them any more. The signed report is also no independent reference, because its author has read the draft. If a draft leaves out the pericardial effusion and the radiologist overlooks it too, both texts agree and the comparison counts a success.

The way out is a small sample without drafts. For a few scans each week, chosen by chance, the radiologist reports without seeing the draft, which is stored in silence. Only these pairs measure the system independently, and they also show whether signed reports have become different since the drafts exist. For rare findings the answer comes slowly: with ten such scans a week, 30 pericardial effusions would take about 40 weeks .

> **Calculation.** Waiting for 30 effusions: 30 ÷ 0.0744 ÷ 10 scans a week = 40 weeks

**A weekly count.** The hospital makes 100 chest CTs a day in our example, so 700 a week. If its drafts name a pericardial effusion as often as CT-RATE has one, about 52 drafts a week contain the finding. By chance alone the number varies between about 38 and 65 in 95 of 100 weeks . A fall by a quarter, to about 39, would still lie in this range and could go unnoticed in one week. Real weeks vary more, for example with the season. If all 18 findings are watched in this way, about one of them leaves its range every week without any reason . The hospital therefore asks for two unusual weeks in a row, or for a change after a known event such as an update, before it stops the system. The price is a delay: after a fall by a quarter, two such weeks in a row come only after about six weeks on average . If a finding disappears from the drafts altogether, the hospital does not wait.

> **Calculation.** Weekly number of drafts with an effusion: 700 × 0.074 = 51.8; 1.96 × √(700 × 0.074 × 0.926) = 13.6; 51.8 ± 13.6 = 38 to 65

> **Calculation.** False alarms with 18 findings: 18 × 0.05 = 0.9 for each week

> **Calculation.** Two low weeks in a row after a fall by a quarter: Chance of a week with at most 38 of 700, at 5.55%: 0.487; Average delay: (1 + 0.487) ÷ 0.487² = 6.3 weeks

A silent run before the start uses the same tools. At 100 scans a day, the 91 pericardial effusions of §1 come together in about 12 days of scans, and at 10 scans a day in four months . The 135 effusions of §1, for a chance of 80% to pass, take about 18 days at 100 scans a day. The labels come from the signed reports, which were written without the drafts.

> **Calculation.** Duration of a silent run for 91 effusions: 91 ÷ 0.0744 = 1,223 scans; 1,223 ÷ 100 = 12 days; 1,223 ÷ 10 = 122 days

Before the start it is also decided who watches these numbers, who may switch the system off, and what the radiologists do on that day. A way of working without drafts has to stay in use.

**To remember.** Keep a random sample of scans that are reported without a draft. Without it, the comparison of drafts and signed reports shows only the errors that someone has noticed.

## 6. Summary

A release is a decision about one version of a system for one purpose. The conditions for it are written down before the final test, because the choice of a score can decide the result. The same answers of one system give a macro F1 of 0.58 and a weighted F1 of 0.84. When the six rarest findings are never written, the first falls by 0.17 and the second by 0.01.

None of our sources gives limits for a report generator on chest CT. They can be derived from the use, from the score of a system that knows nothing about the patient, and from the number of cases. The last point is often the hardest. In a test set of 400 scans, about 30 show a pericardial effusion, and a sensitivity can then be known only to within about 17 points. A system with a true sensitivity of 62% would reach a lower limit of 50% in only about one of four such tests.

The tests on stored scans cover each finding, with a limit for missed and one for invented ones, the side, a second labeller, exchanged scans, and scans from later months. They hold for the version that was tested. A version with fewer bits or on another server is a new one. The studies on fewer bits that we compared concern language models with text. They show losses, gains, and one gain that probably came from the judge, and none concerns reports on CT.

In all five experiments with radiologists the help came with shorter times. The makers ran every one of them. Two began for all readers without the system, so that practice may explain a part. The largest gave scores and maps in place of drafts, and for the chest its gain in time was not certain. Harm, benefit to patients, and routine reporting remain unmeasured.

The rules for medical products change, and the official texts that have to be read on the question whether such a program is a medical product are not among our sources. After the start, the comparison of drafts and signed reports shows the errors that someone noticed. A random sample without drafts is needed for the others.

**The series as a whole.** These lectures followed a chest CT from the scanner to the signed report. They show how such a system is built, which choices limit each other, and how one can test whether a report depends on the scan. For nine of the fifteen decisions in Lecture 5.1 §4, they can name comparisons. In eight of these nine, the comparisons come from one or two groups or point in different directions. For four decisions we found no comparison on chest reports.

Two larger questions remain open. The first is which complete design is best. Finished systems have been compared within one test (§2), but they differ in data, encoder, language model, and training at the same time, and each team had its own system in its table. The second is whether patients are better off with such a system. It needs trials in routine work, probably at many hospitals. A single hospital can still answer smaller questions with its own scans, two labellers, and a few willing radiologists: which findings its system misses, and which errors of the drafts remain in the signed reports.

**To remember.** Four sentences belong in every request for a release: this is the version, this is its use, these were the conditions and their date, and this is what we did not test.

## 7. Open questions

We searched the publications collected for this series for words such as reader study, crossover, washout, workflow, turnaround, drift, monitoring, quantisation, and regulation. The following questions remained open there. Other publications may have answered them.

- **Do drafts change what happens to patients?** No study that we found reports an outcome of patients. It would need a trial in routine work, with an ethics committee and probably many hospitals.
- **How often does an omission of the draft survive in the signed report?** The studies compare times, preferences, and scores of whole reports. Drafts with known errors would give a first estimate with few scans.
- **What do 8 or 4 bits do to reports on CT?** One hospital could answer it for its own system and for frequent findings with two runs over the same scans. Rare findings need more cases (§3).
- **Which sensitivity is enough for which finding?** This is no technical question. It needs radiologists, the doctors who ask for the scan, and patients.
- **How fast do report generators age?** CARE’s result on later patients concerns scores for diseases at one hospital over four months. We found no such measurement for reports.

**To remember.** One hospital with one GPU can give a first answer to the second and the third question. It holds for its own system, and other groups can repeat the test with theirs.

## 8. Check yourself

**Explain**

1.  Why are the conditions for a release written down before the final test?
2.  Why can a weighted F1 stay nearly the same when a finding is never written?
3.  Why does the lower end of the interval have to reach the limit, and not the measured value?
4.  Why is a signed report no independent reference for the draft on which it is based?

**Estimate**

5.  A finding occurs in 10% of the scans. A system never writes it. What are its positive F1, its accuracy, and its weighted F1 for this finding?
6.  In Figure 2, the macro F1 is 0.582 with all findings. A finding with an F1 of 0.43 is lost. By how much does the mean over 18 findings fall?
7.  A finding occurs in 5% of the scans. How many scans does a hospital need for 90 cases?
8.  A group reads 60 drafts by hand and finds no wrong side. Which rate of wrong sides is still possible? Use the rule that the upper limit is about 3 divided by the number of drafts.

**Diagnose**

9.  A company shows an F1 of 0.61 for its report generator. The hospital receives a version with 4 bits, “for speed”. What is missing?
10. In a study, radiologists report 20 scans alone in the first week and the same scans with drafts in the second week. They need 30% less time. What do you ask?
11. Three months after the start, 98% of the drafts are signed without a change. The head of the department is pleased. What do you propose?
12. The written condition asks for two labellers, each with its own list. A system passes with the 18 labels and fails with a language model that extracts 60 findings. The team wants to report the first result only. What do you answer?

**Decide**

13. The constructed hospital has 400 test scans. Its system finds 19 of 30 pericardial effusions, and the condition was a lower limit of 50%. All other conditions are met. What do you decide?
14. The hospital can pay for one study with radiologists. Do you measure the time or the errors that remain?

Answers

1.  A team has many scores, labellers, and versions. If the limit is chosen afterwards, one of them will nearly always pass (§1).
2.  For a rare finding, nearly the whole weight lies on the negative class, and “no” is right for most scans (§1).
3.  The measured value of a small sample can be high by chance. The lower end protects against this, and it also makes visible that too few cases were tested (§1).
4.  The radiologist has read the draft. An omission that both overlook appears as agreement (§5).
5.  The positive F1 is 0 and the accuracy is 0.90. The negative F1 is 2 × 0.90 ÷ (2 × 0.90 + 0.10) = 0.947, so the weighted F1 is 0.90 × 0.947 = 0.85 (§1).
6.  By 0.43 ÷ 18 = 0.024. The new mean is 0.558 (§1).
7.  90 ÷ 0.05 = 1,800 scans (§1).
8.  About 3 ÷ 60 = 5% (§2).
9.  A test of this version. The F1 belongs to another one. It also needs the average, the labeller, the scans, and a result on own scans (§1, §3).
10. Whether half of the readers or scans had the other order, how long the pause was, and who ran the study. Memory and practice can explain a part of the gain. The errors in the reports are missing as well (§4).
11. To look at a random sample that is reported without a draft, and at the time that is spent on each case. The number can mean good drafts or missing checks (§5).
12. That the condition named both labellers. The reports on which they disagree have to be read. Because the two lists differ, the cause can lie in the longer list and not in the reading, which is why §2 lets both read the same findings. A narrower use, in which only the 18 findings are promised, is a changed condition. It is written down first and then tested with new scans (§1, §2).
13. The condition is not met: 19 of 30 is 63%, and the interval begins at about 46%. The hospital does not release the system for this use. The result does not show that the system is bad, since one with a true sensitivity of 62% would fail in about three of four such tests. The hospital can collect more effusions and test again, with a number of cases that is fixed beforehand. Or it states a new use without this finding, tells the radiologists that the finding was tested and the condition not met, and tests with new scans (§1).
14. The errors that remain, compared with reports written without drafts, and the time as a second result. A gain in time does not make up for omissions that are passed on to the signed report, and the studies we found have not counted them (§4).

## 9. Limits of the evidence

- **Limits that are ours.** All numbers in the conditions, the list of §2, the trial for the hospital, and the table of §5 are proposals. We found no study that shows that a system that meets them is safe.
- **Rebuilt counts.** The main calculation uses a published table with two decimals. It concerns answers to questions and volumes that the authors had used before. They call related results on these volumes single runs, and do not say how many runs stand behind this table. The size of the effect would differ for another system. That a mean can hide a lost finding follows from the arithmetic.
- **Simple intervals.** For the sensitivity and the differences we used the usual approximation. It is rough for 30 cases, and more so near 0 or 100%. In the examples for the sensitivity, Wilson’s formula gives the same numbers of cases that pass. For the false alarms it does not, and there we used Wilson’s.
- **The constructed hospital.** Its 100 scans a day and its frequency of effusions, taken from CT-RATE, are assumptions. In another hospital, or with another labeller, the numbers of cases change.
- **Tests by the makers.** All studies with radiologists were made by those who built the systems. In CARE’s larger study, the list of the authors’ contributions names eleven of the twelve readers.
- **Small numbers.** The wrong hints in CARE’s study belong to 24 scans, ten of the chest. NV-Reason-CT’s study has five chest scans, and Astra’s 40.
- **Text in place of CT.** The results on fewer bits in §3 come from language models without images. The one exception concerns networks that outline structures and write no text.
- **Preprints.** Most of the papers had not been published in a reviewed form in the versions we read.
- **Rules.** We hold copies of single pages and notices from 2 and 3 December 2026, and not the full laws. The lecture gives no legal advice.

The lecture does not treat how scores of reports are built (see Lecture 4.4), licences (see Lecture 5.1 §2), the protection of patient data, or the cost of a system.

Table of evidence

| Result                                                 | Source                                                         | Kind of evidence                                  | Cases and conditions                                                                                                                                                                                                                                                         |
|:-------------------------------------------------------|:---------------------------------------------------------------|:--------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Macro F1 0.58, weighted F1 0.84                        | (Wang et al. 2026d), weighted value ours                       | preprint, own system, number of runs not stated   | validation set of CT-RATE, used before by the authors, answers to 18 questions, compared with the labels of CT-RATE [Wang et al. 2026d, C.4 Per-Finding Evaluation]. The system was trained on CT-RATE [Wang et al. 2026d, Section 4.1 Experimental setup, ‘Implementation’] |
| Effect of lost findings, number of cases, weekly range | our calculations                                               | calculated                                        | frequencies of CT-RATE                                                                                                                                                                                                                                                       |
| Recall 23.3% with a list of 1,028 findings             | (Er et al. 2026)                                               | preprint, by a competing team                     | CT-RATE, language model as labeller                                                                                                                                                                                                                                          |
| Macro F1 0.627 with 18 labels                          | (Yu et al. 2026)                                               | preprint, by a competing team                     | 3,039 volumes of the validation set of CT-RATE, RadBERT                                                                                                                                                                                                                      |
| Later patients: AUROC 0.032 lower for the chest        | (Zhuang et al. 2026)                                           | preprint, own system, registered study            | one hospital, 2,194 patients with chest CT, partly another selection. The internal test was smaller, for the question whether a scan is normal 257 cases against 2,194 [Zhuang et al. 2026, Table 36]                                                                        |
| F1 shifted by 0.01 on another server                   | (Liang et al. 2026b)                                           | preprint, one observation                         | reports on CT-RATE                                                                                                                                                                                                                                                           |
| −1.9 to −19.7% and more with fewer bits                | (Twagirayezu and Mitra 2026)                                   | preprint                                          | five language models, questions in text from MedQA, MedMCQA, Med-HALT, and HealthBench [Twagirayezu and Mitra 2026, Table 1]                                                                                                                                                 |
| Accuracy up, supporting reasons down with 4 bits       | (When Quantization Preserves Accuracy but Not Evidence: Expla) | conference paper                                  | means of four models on one of three tests                                                                                                                                                                                                                                   |
| Drafting 379.5 to 271.5 s and 539 to 373 s             | (Wang et al. 2026b)                                            | preprint, own system, balanced order              | 40 chest scans, four radiologists                                                                                                                                                                                                                                            |
| Drafting 224 to 158 s                                  | (Zhuang et al. 2026)                                           | preprint, own system                              | 20 scans of FLARE25, chest and abdomen, called internal by the paper, four radiologists                                                                                                                                                                                      |
| Accuracy 78.3 to 91.5%, 27 to 18 s                     | (Zhuang et al. 2026)                                           | preprint, own system, registered, order by chance | 310 scans, 12 radiologists, one hospital                                                                                                                                                                                                                                     |
| 68.8 to 76.0%, 4.2 to 2.8 minutes                      | (Qian et al. 2026 (ACTOR))                                     | conference paper, own system, fixed order         | 100 cases, three radiologists                                                                                                                                                                                                                                                |
| 26.25 to 13.13 minutes                                 | (Myronenko et al. 2026)                                        | preprint, own system, same sitting                | ten scans, two radiologists                                                                                                                                                                                                                                                  |
| Status and dates of rules                              | official pages                                                 | texts of authorities                              | copies of 2 and 3 December 2026                                                                                                                                                                                                                                              |

**To remember.** The firmest statements here are arithmetic: what an average hides, and how many cases an interval needs. The weakest are the gains by drafts, because nobody outside the teams has repeated them.

## Further reading

- Zhuang et al. (2026): *CARE*, with a silent run at four hospitals and the largest experiment with readers in our collection (Zhuang et al. 2026).
- Wang et al. (2026): *Astra*, drafts for chest and abdominal CT in a balanced order (Wang et al. 2026b).
- Myronenko et al. (2026): *NV-Reason-CT*, with a small study that names its own limits (Myronenko et al. 2026).
- *ACTOR* (2026): questions on chest CT, with readers alone, with help, and the system alone (Qian et al. 2026 (ACTOR)).
- Wang et al. (2026): *Rad-VL-JEPA*, whose table for each finding is the basis of the main calculation (Wang et al. 2026d).
- Twagirayezu and Mitra (2026): five language models with 8 and 4 bits on medical questions (Twagirayezu and Mitra 2026).
- Rasmussen and Qin (2026): two rules for scoring that reverse a comparison of the same models (Rasmussen and Qin 2026).
- Ye et al. (2026): a review that orders the steps from stored scans to trials with patients and observation after the start [Ye et al. 2026, Section 6.4 From Benchmarks to Traceable and Clinical-Grade Intelligence].
- FDA: the list of devices with artificial intelligence (List of Artificial Intelligence-Enabled Medical Devices). EU: Articles 6 and 113 of the AI Act (AI Act Service Desk - Article 6: Classification rules for hi), (AI Act Service Desk - Article 113: Entry into force and appl). Read the present version.
- Lecture 1.3 on averages and intervals, Lecture 2.3 on tests that edit the scan, and Lecture 4.4 on the scores of reports.

## References

- 5C Network report 2026. From Slices to Reports: The State of AI in Cross-Sectional Medical Imaging. https://www.5cnetwork.com/research/from-slices-to-reports-2026.pdf
- AI Act Service Desk - Article 113: Entry into force and appl. AI Act Service Desk - Article 113: Entry into force and application. https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-113
- AI Act Service Desk - Article 6: Classification rules for hi. AI Act Service Desk - Article 6: Classification rules for high-risk AI systems. https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-6
- AI-Enabled Device Software Functions. AI-Enabled Device Software Functions. https://www.fda.gov/regulatory-information/search-fda-guidance-documents/artificial-intelligence-enabled-device-software-functions-lifecycle-management-and-marketing
- Er et al. 2026. Reliable and grounded reporting of any computed tomography scan with FORA. https://arxiv.org/abs/2611.32823
- Federal Register, Volume 89 Issue 233 (Wednesday, December 4. Federal Register, Volume 89 Issue 233 (Wednesday, December 4, 2024). https://www.govinfo.gov/content/pkg/FR-2024-12-04/html/2024-28361.htm
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Integrating the Healthcare Enterprise. Integrating the Healthcare Enterprise. https://www.ihe.net/uploadedFiles/Documents/Radiology/IHE_RAD_Suppl_AIR.pdf
- Liang et al. 2026b. When Do Cheap Probes Predict Expensive Training? Probing 3D-CT Encoders for Text Generation. https://arxiv.org/abs/2607.22771
- List of Artificial Intelligence-Enabled Medical Devices. List of Artificial Intelligence-Enabled Medical Devices. https://www.fda.gov/medical-devices/software-medical-device-samd/artificial-intelligence-enabled-medical-devices
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Qian et al. 2026 (ACTOR). ACTOR: Agentic CT Reasoning with Radiologist-Aligned Actions. https://aclanthology.org/2026.emnlp-main.2402.pdf
- Qu et al. 2025. Post-Training Quantization for 3D Medical Image Segmentation: A Practical Study on Real Inference Engines. https://arxiv.org/abs/2501.17343
- Rasmussen and Qin 2026. When Calibration Depends on the Scoring Rule: Quantized Biomedical LLM Classification. https://arxiv.org/abs/2608.03854
- Twagirayezu and Mitra 2026. The Effect of Quantization on Clinical Benchmarks: Accuracy and Safety Across Model Families. https://arxiv.org/abs/2609.22216
- Wang et al. 2026b. Astra: a generalizable report generation foundation model for 3D computed tomography. https://arxiv.org/abs/2605.31437
- Wang et al. 2026d. Decoupling Perception from Generation for Agentic 3D CT Report Generation. https://arxiv.org/abs/2611.29167
- When Quantization Preserves Accuracy but Not Evidence: Expla. When Quantization Preserves Accuracy but Not Evidence: Explanation-Aware Post-Training Quantization for Medical LLMs. https://aclanthology.org/2026.emnlp-main.1828.pdf
- Ye et al. 2026. Volumetric Radiology AI in the Era of Multimodal Large Language Models. https://arxiv.org/abs/2608.20549
- Yu et al. 2026. ULTRA: A Unified Lifted Transformer for 3D CT Vision-Language Pretraining with 2D X-rays. https://arxiv.org/abs/2612.00288
- Zhuang et al. 2026. A generalizable vision-language CT foundation model for real-world clinical utility. https://arxiv.org/abs/2612.02207
