# Evaluation of CT Encoders

Source: https://xserban.github.io/folia/ct-vlm/posts/p1-3-benchmarks/ · Version 0.28 (2026-12-28) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Moreno-Aguado et al. 2026, Table 1], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what the published score of a CT encoder means, and when two scores can be compared. The lecture assumes Lecture 1.1, which explains the four findings of the constructed scan, and Lecture 1.2, which explains how the encoders are trained. It assumes no knowledge of clinical statistics.*

## Introduction

An encoder turns a CT scan into features, and Lecture 1.2 describes how such encoders are trained. This lecture asks how we learn whether one of them is good, and whether it is better than another. The question decides which encoder is built into a system that writes reports, and it is harder than the tables in the papers suggest.

These tables have a row for each model and a column for each data set, and they invite the reader to compare numbers. Two of the numbers return in every paper. The AUROC is the probability that a model gives a scan with a finding a higher score than a scan without it, so 0.5 is chance and 1 is perfect. The F1 score combines two rates of a model that answers yes or no: how many of the present findings it reports, and how many of the reported findings are present.

Neither number belongs to the model alone. Both depend on the scans that were tested, on the source of the correct answers, and on the way in which features were turned into an answer. F1 depends, in addition, on the score from which the model says “yes”, on how frequent the finding is, and on the kind of average. The same model can therefore receive very different values, and all of them can be correct.

**Running example.** The example of this lecture is a real one: CT-CLIP, tested on CT-RATE, a public data set of chest CT scans with labels for 18 findings. The weights of the model have been published, and several groups have tested them again. For these same weights we collected thirteen values of the AUROC on CT-RATE. Each is a mean over findings. For two of them, in the papers on fVLM and HLIP, the text does not say who ran the test. They run from 0.574 [Moreno-Aguado et al. 2026, Table 1] to 0.770 [Ko et al. 2026, Table S12]. The published F1 runs from 0.28, a macro F1 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’] to 0.71, a weighted F1 [Zhao et al. 2025a, Table 2]. These are two different averages, which the background explains. Figure 1 shows them.

Beside it stands the constructed scan of the series, with its nodule of 6 mm, its small effusion beside the left lung, its calcium in a coronary artery, and its small effusion around the heart. It shows what a test asks about a single patient, and what it does not ask.

**Figure 1.** Published results of the same encoder on CT-RATE, one row for each value. The rows of CT-CLIP concern the published weights, and what differs is the test. *Try:* change to the F1 score, or to another encoder. Hollow marks come from papers that do not say who ran the test. *Simplified:* the tests also differ in the number of scans and, for fVLM, HLIP, and COLIPRI’s own test with sentences, in the findings. COLIPRI was published in several versions, which are not kept apart.

A difference of almost 0.20 for one set of weights is larger than most differences between models that such tables are meant to show. The lecture therefore takes a published number apart and asks of each part how much it can change the result.

**Outline.** The background explains the measures. §1 describes the data sets and shows that their labels come from reports. §2 compares the ways to test an encoder. §3 contains the main calculation, in which one classifier receives F1 scores between 0.20 and 0.78. §4 asks which differences exceed chance, and §5 how choices made on the test set raise a score. §6 applies all of this to the published results. §7 asks whether an inexpensive test of an encoder predicts the quality of the reports that a language model will write from it.

Papers give the AUROC as 0.73 or as 73. We write AUROC, F1, and the other scores from 0 to 1 throughout, also where a source uses the other form, and we give differences in the same way.

**To remember.** Read a published score as the result of a model and a test together. Before you attribute a difference to the model, make sure that the tests agree.

## Background

**In short.** A classifier gives each scan a score, and a threshold turns the scores into answers. Sensitivity and specificity describe these answers, and the precision also depends on how frequent the finding is. The AUROC judges only the order of the scores and needs no threshold. The F1 judges answers, and it can be understood only together with its threshold, its kind of average, and the frequency of the finding.

### Scores and thresholds

A classifier for one finding gives each scan a number, its *score*. A high score means that the finding is likely. To obtain an answer, we choose a threshold and say “yes” for all scans above it. Compared with the correct answer, the *label*, each scan then falls into one of four groups.

|                  | Finding present             | Finding absent                     |
|:-----------------|:----------------------------|:-----------------------------------|
| **Answer “yes”** | true positive (TP)          | false positive (FP), a false alarm |
| **Answer “no”**  | false negative (FN), a miss | true negative (TN)                 |

Three shares describe the result. The sensitivity, also called recall, is the share of the scans with the finding that receive a “yes”, TP/(TP + FN). The specificity is the share of the scans without it that receive a “no”, TN/(TN + FP). The precision is the share of the “yes” answers that are right, TP/(TP + FP).

The first two look at scans with and without the finding separately. The precision mixes them, and so it depends on the prevalence $\pi$, the share of scans that have the finding. If a finding is rare, even a small share of false alarms among the many scans without it exceeds the few correct answers. With the sensitivity $\mathrm{Se}$ and the specificity $\mathrm{Sp}$,

$$
\text{precision} = \frac{\pi\,\mathrm{Se}}{\pi\,\mathrm{Se} + (1-\pi)(1-\mathrm{Sp})}.
$$

The numerator counts the correct “yes” answers, and the second term of the denominator the false alarms.

**To remember.** Sensitivity and specificity describe the classifier at a threshold. Precision describes the classifier in a population, so ask for the prevalence before you judge it.

### The AUROC

A lower threshold finds more, and it raises more false alarms. The *ROC curve* shows this exchange. It plots the sensitivity against 1 − specificity, the share of the scans without the finding that raise a false alarm, for all thresholds. The AUROC is the area under this curve. It equals the probability that a randomly chosen scan with the finding has a higher score than a randomly chosen scan without it.

Two properties follow. The AUROC needs no threshold, because it only uses the order of the scores. It also does not depend on the prevalence, as long as the scans with and without the finding remain of the same kind. For these reasons it is the usual measure for encoders. Its weakness is the reverse of its strength. An AUROC says how well scans can be ordered, and not how many alarms a radiologist would see, or how many of them would be false.

A test with several findings has one AUROC for each. The papers report their mean, in which every finding has the same weight. When we write “AUROC on CT-RATE”, we mean this mean over 18 findings.

**To remember.** Use the AUROC to compare how well encoders order the same scans. If you want to know how many alarms would be raised, ask in addition for the sensitivity and the specificity at a threshold, and for the prevalence.

### The F1 score and its averages

F1 is the harmonic mean of precision and sensitivity. Written with the counts of the table,

$$
F_1 = \frac{2\,\mathrm{TP}}{2\,\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}.
$$

True negatives do not occur in it. The formula can also be applied to the absence of the finding, with the roles of “yes” and “no” exchanged: 2 TN/(2 TN + FP + FN). We call the first the *positive F1* and the second the *negative F1*. For a rare finding the negative F1 is high almost by itself, because most scans are true negatives.

A test with 18 findings needs one number, and there are three common ways to obtain it.

- **Macro F1.** The positive F1 is calculated for each finding, and the values are averaged with equal weight. A rare finding counts as much as a common one. In this series, macro F1 always means this.
- **Weighted F1.** For each finding, the positive and the negative F1 are averaged, weighted by the number of scans with and without the finding. The results are then averaged over the findings. If a finding occurs in 7% of the scans, 93% of the weight lies on the negative F1. Papers often call the result simply “F1”, and we call it the weighted F1. The same name is also used for another average, in which only the positive F1 of each finding enters, with more weight for frequent findings. We do not use it in this sense.
- **Micro F1.** TP, FP, and FN are added over all findings, and one F1 is calculated from the sums. Common findings dominate it. The micro F1 is often used for generated reports.

Figure 2 shows a finding that is as rare as fluid around the heart in CT-RATE. Its classifier has the quality of CT-CLIP, and the marked threshold treats both groups alike, so that sensitivity and specificity are equal.

**Figure 2.** Scores of a classifier with an AUROC of 0.73 for a finding in 7.4% of the scans. Only one alarm in seven is right, although sensitivity and specificity are both 67%. *Try:* increase the share of scans with the finding to 50%. Sensitivity and specificity stay the same, and the precision and the positive F1 rise to 0.67. *Simplified:* the scores follow two normal curves of equal width, which we chose. The scores of real models have other shapes.

Two measures between AUROC and F1

Two further measures do without one threshold fixed for all models. The first depends on the prevalence, and the second does not.

The area under the curve of precision against sensitivity, the AUPRC, shows how much precision remains when more is to be found. A model that guesses reaches a value equal to the share of positive cases [Saito and Rehmsmeier 2015, PRC: The PRC plot shows the relationship between precision and sensitivity, and its basel…], and not 0.5. An AUPRC of 0.20 is therefore good for a finding in 7% of the scans and useless for one in 45%. COLIPRI’s authors report it beside the AUROC.

The *sensitivity at a fixed specificity* states, for example, how many findings a model detects if it may raise a false alarm in 10% of the healthy scans. This comes closest to a clinical question. In the tests of encoders on CT-RATE that we hold it is not reported.

**To remember.** If you may ask for one more number beside the AUROC, ask for the sensitivity at a stated specificity, for each finding.

**To remember.** AUROC judges the order of the scores, and F1 judges answers. An F1 score is complete only with its threshold, its kind of average, and the prevalence of the finding.

## 1. Data sets and their labels

**In short.** Most encoders for chest CT are tested on two public data sets, CT-RATE from Turkey and RAD-ChestCT from the United States. Encoders for the abdomen are tested on the Merlin data set. In all three, a program read the correct answers from the radiologists’ reports, and nobody marked the findings in the images. A high score therefore means agreement with the report. The test set of CT-RATE also exists in several versions, and one patient can count more than once.

A test needs scans and correct answers. For thousands of scans nobody can afford to let several radiologists look for 18 findings again. The answers are therefore taken from what already exists, the reports of the daily work. This decision makes large tests possible, and it determines what they measure.

### Three data sets

|                       | CT-RATE                                                                          | RAD-ChestCT                                                                                                                                   | Merlin data set                                                         |
|:----------------------|:---------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------|
| Region                | chest                                                                            | chest                                                                                                                                         | abdomen                                                                 |
| Origin                | one university hospital in Istanbul [Li et al. 2026a, S0.1 Data quality control] | the hospitals of Duke University [Draelos et al. 2020, Section 2.1 Chest CT Data Set Preparation]                                             | Stanford [Myronenko et al. 2026, Section 5.2 Merlin dataset evaluation] |
| Patients              | 21,304 [Myronenko et al. 2026, Section 4.1 Datasets]                             | 19,993 [Draelos et al. 2020, Abstract]                                                                                                        | 18,317 [Myronenko et al. 2026, Section 5.2 Merlin dataset evaluation]   |
| Examinations          | 25,692                                                                           | 36,316 volumes [Draelos et al. 2020, Abstract], of which 3,630 are public [Myronenko et al. 2026, Section 5.3 RAD-ChestCT dataset evaluation] | 25,494                                                                  |
| Used for testing      | 1,564 examinations of 1,304 patients                                             | the 3,630 public scans                                                                                                                        | about 5,100                                                             |
| Findings tested       | 18                                                                               | 16                                                                                                                                            | 30                                                                      |
| Labels made by        | a language model, prepared with 1,000 annotated reports                          | fixed rules                                                                                                                                   | search for phrases                                                      |
| Finding not mentioned | counts as absent                                                                 | counts as absent                                                                                                                              | left out of the test                                                    |

No model in this lecture was trained on RAD-ChestCT, as far as its authors say. It thus serves as an *external* test, with other scanners, patients, and radiologists. The Merlin data set has the same name as an encoder that was trained on it. We therefore always write “Merlin model” or “Merlin data set”.

**To remember.** Scores on two data sets belong to two tests. Before you set them side by side, compare the region of the body, the number of findings, and the way in which the labels were made.

### Labels read from reports

For CT-RATE, 1,000 reports were annotated by hand for 18 findings [Hamamci et al. 2024b, CT-RATE: Pairing CT volumes with radiology text reports]. RadBERT, a language model for radiology reports, was trained on 800 of them, checked on the other 200, and then labelled the other 24,692 reports [Hamamci et al. 2024b, Creating the CT-RATE dataset]. Such a program is called a labeller. If a report does not mention a finding, the label is “absent” [Hamamci et al. 2024b, Creating the CT-RATE dataset].

RAD-ChestCT uses rules instead. In a test on 427 reports [Draelos et al. 2020, Section 2.2 Automated image labeling through analysis of radiology reports], their F1 score was 0.976 on average [Draelos et al. 2020, Abstract]. This was measured for 9 of the 83 labels [Draelos et al. 2020, Section 2.2 Automated image labeling through analysis of radiology reports]. The reference was again a reading of the *report*. The number shows that the rules understand the text. It says nothing about whether the text describes the scan completely.

Three consequences follow for every score.

1.  **A correct model can be marked wrong.** What the radiologist saw and did not write, or overlooked, counts as absent.
2.  **The definition of “absent” differs.** CT-RATE counts silence as absence. The labels of the Merlin data set distinguish present, explicitly absent, and not mentioned [Myronenko et al. 2026, Section 5.2 Merlin dataset evaluation, ‘5.2.1 Merlin abnormality classification’], and the last group is left out.
3.  **A label is silent about everything except presence.** Size, side, and place are lost.

**What the test asks about the constructed scan.** With a complete report the scan has four positive labels, “lung nodule”, “pleural effusion”, “coronary artery wall calcification”, and “pericardial effusion”, and 14 negative ones. The labels do not state that the nodule measures 6 mm, that it lies in the right lower lobe, or that the effusion is on the left. A model that sees a nodule in the wrong lung receives full credit. Suppose now that the radiologist left out the small effusion around the heart. The label becomes “absent”, and a model that detects the fluid is charged with a false alarm.

How often labels are wrong is known only in part. The authors of ORGANIC-3D examined the released labels of the Merlin data set again and report that 74% of the positive findings had no label [Liu et al. 2026b, Section 4.1 Datasets]. With their own labels, made by one language model and confirmed by a second [Liu et al. 2026b, Section 4.1 Datasets], the AUROC of the Merlin model on its own data set is 0.603 instead of 0.643 [Liu et al. 2026b, Table 1]. For CT-RATE we hold no comparison of the labels with the images.

The 18 findings of CT-RATE

The table explains each finding in a few words and gives the share of the 3,039 scans of the test set with a positive label, as listed by the authors of Rad-VL-JEPA [Wang et al. 2026d, Table 9]. The mean of the 18 shares is 19%, and the most frequent finding is six times as common as the rarest.

| Finding                            | What it means                                                                                                            | Share |
|:-----------------------------------|:-------------------------------------------------------------------------------------------------------------------------|------:|
| Lung nodule                        | round or irregular spot in the lung, at most 3 cm [Nodule diagnostic algorithms in screening (PMC7947388), Introduction] | 44.8% |
| Lung opacity                       | any area of the lung that is denser than normal                                                                          | 39.0% |
| Arterial wall calcification        | calcium in the wall of the aorta or another large artery                                                                 | 28.5% |
| Pulmonary fibrotic sequela         | scar in the lung, left by an earlier disease                                                                             | 27.3% |
| Lymphadenopathy                    | enlarged lymph nodes                                                                                                     | 26.0% |
| Coronary artery wall calcification | calcium in the arteries of the heart                                                                                     | 25.2% |
| Atelectasis                        | part of the lung that is collapsed or not fully expanded                                                                 | 23.5% |
| Emphysema                          | destroyed air spaces, darker than normal lung                                                                            | 19.7% |
| Consolidation                      | air spaces filled with fluid or cells, which hide the vessels                                                            | 19.1% |
| Hiatal hernia                      | part of the stomach pushed up into the chest                                                                             | 13.7% |
| Pleural effusion                   | fluid between lung and chest wall                                                                                        | 12.4% |
| Peribronchial thickening           | thickened walls of the airways                                                                                           | 11.7% |
| Bronchiectasis                     | permanently widened airways                                                                                              | 10.9% |
| Cardiomegaly                       | enlarged heart                                                                                                           | 10.7% |
| Medical material                   | tubes, pacemakers, and other devices                                                                                     | 10.3% |
| Mosaic attenuation pattern         | patchwork of lighter and darker lung                                                                                     |  8.3% |
| Interlobular septal thickening     | thickened walls between the smallest units of the lung                                                                   |  8.2% |
| Pericardial effusion               | fluid around the heart                                                                                                   |  7.4% |

**To remember.** Look up the share of a finding before you compare its score with that of another. A score for “lung opacity” rests on far more positive scans than one for “pericardial effusion”.

**To remember.** Ask what a labeller does when the report is silent about a finding. If silence counts as absence, some of the errors charged to a model may be omissions in the report.

### Versions of the test sets

CT-RATE was divided by patient into a training part and a validation part [Myronenko et al. 2026, Section 4.1 Datasets]. A separate test part was not released [Khlaut et al. 2026b, Table 6], so the papers report their results on the validation part. We call it the *test set*, because that is how it is used, and §5 returns to the consequences.

It is counted in three ways, because one examination can be calculated into several volumes (see Lecture 1.1 §1).

- **3,039 volumes** in the original list.
- **3,002 volumes** in a corrected list, without 37 volumes that do not show the chest [Myronenko et al. 2026, Section 4.1 Datasets], most of them scans of the head.
- **1,564 examinations**, each counted once [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation].

The volumes of one examination share the report and its labels [Myronenko et al. 2026, Table 2]. They are therefore not independent cases, which §4 takes up.

On RAD-ChestCT, the findings have to be translated first, because its list differs from that of CT-RATE. The usual translation leaves out one finding and joins the two kinds of calcium [Myronenko et al. 2026, Section 5.3 RAD-ChestCT dataset evaluation], so that 16 findings remain. Other translations are also in use [Myronenko et al. 2026, Section 5.3 RAD-ChestCT dataset evaluation]. Two papers can thus both report “16 findings on RAD-ChestCT” and mean different ones.

**To remember.** State with each score which version of the test set was used, whether volumes or examinations were counted, and how the findings were translated. In every version, the score measures agreement with what a radiologist wrote. To claim that a model sees a finding, or its side or size, a test with labels from the image is needed.

#### Errors in the labels (research level)

The effect of one kind of label error can be calculated. Suppose that a share $\eta$ of the positive labels is false, for example because the labeller overlooked a negation, and that the model gives these scans the scores of scans without the finding. Such a scan is ranked above a truly negative one with a probability of one half. If $A$ is the true AUROC, the measured one is

$$
A_{\text{measured}} = (1-\eta)\,A + \tfrac{1}{2}\,\eta .
$$

With 10% false positive labels, 0.87 becomes about 0.83. For this finding, all models are pulled towards 0.5 in the same way, so their order would remain and the differences between them would shrink. The order by the mean over several findings can change if the share of false labels differs between the findings.

> **Calculation.** AUROC with false positive labels: Share of false positive labels 10%, true AUROC 0.87; 0.9 × 0.87 + 0.1 × 0.5 = 0.833

This holds only if the errors are independent of the model. An encoder trained on reports from the same hospital can learn what these radiologists usually omit. It then agrees with an incomplete label, and it is rewarded for this. The authors of VoxelFM give a related explanation for the lead of the Merlin model on its own data set: it was trained with the reports from which the labels were taken [Moreno-Aguado et al. 2026, Section 2.1 Classification]. They offer it as likely and did not test it.

**To remember.** For a single finding, errors that are the same for all models shrink differences. Errors that one model has learned from the same kind of report can reverse them.

## 2. Evaluation protocols

**In short.** An encoder produces features and no diagnoses, so every test adds something that turns features into answers. This can be a comparison with two sentences, a small classifier trained on labels, further training of the whole encoder, or a language model that answers questions. Each addition measures something else, and the same encoder can score well with one and badly with another. A score therefore belongs to the encoder and the protocol together.

The features of a scan are a list of some hundred numbers without names. Nothing in them says “effusion”. A *protocol* is the rule that produces a score for each finding from them. Four are in use, and they differ in how much they learn from the labels of the data set on which they are tested.

| Protocol          | What is added to the encoder                      | Labels of CT-RATE used | What the score describes            |
|:------------------|:--------------------------------------------------|:-----------------------|:------------------------------------|
| Zero-shot         | two sentences for each finding                    | none                   | whether image and sentence match    |
| Probe             | a small classifier on fixed features              | training part          | what the features contain           |
| Fine-tuning       | a classifier, and further training of the encoder | training part          | how well the encoder can be adapted |
| Generated answers | a language model that is asked about each finding | often, in its training | the whole system                    |

### Zero-shot classification

An encoder that was trained to match scans with reports can be asked by comparison. This is called zero-shot classification, because no labelled examples are needed. CT-CLIP compares the scan with the sentences “Pericardial effusion is present.” and “Pericardial effusion is not present.” If $v$ is the vector of the scan and $u^{+}$ and $u^{-}$ are those of the two sentences, the score is

$$
P(\text{present}) = \frac{e^{\cos(v,\,u^{+})/\tau}}{e^{\cos(v,\,u^{+})/\tau} + e^{\cos(v,\,u^{-})/\tau}} .
$$

The cosine measures how similar two vectors are, and the temperature $\tau$ is a number learned in training that stretches the differences. The score exceeds 0.5 when the first sentence is the more similar one. It looks like a probability, but nothing has made it one: among the scans with a score of 0.8, the finding need not be present in 80%.

The result depends on the encoder of the image, on that of the text, and on the sentence. The authors of COLIPRI show how much the wording matters. With “{finding} present” and “no {finding} present”, their model reached an AUROC of 0.815 [Wald et al. 2025b, Table 0.B.9]. With “{finding} is observed” and “{finding} is absent”, which mean the same, it reached 0.653, or 0.16 less. The test used 1,197 volumes [Wald et al. 2025b, Appendix 0.A Development framework, ‘CT-RATE’] that the authors had separated from the training part of CT-RATE. They conclude that one should keep to the kind of negation used in training [Wald et al. 2025b, Appendix 0.B Extended methods and ablations, ‘OSL sensitivity to different prompt templat…]. The Merlin model shows the same sensitivity in a test by the authors of NV-Reason-CT. Its AUROC on CT-RATE was 0.662 with “No {finding}.” [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’] and 0.593 with “{finding} is not present.” [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’].

Short sentences also differ from the long reports on which the encoders were trained. One remedy replaces each sentence by the mean vector of many real reports with or without the finding. In the test of ORGANIC-3D, this raised the encoder Jolia from 0.753 [Liu et al. 2026b, Table 1] to 0.810 [Liu et al. 2026b, Table 1]. Another averages over several wordings, so that no sentence has to be selected [Khlaut et al. 2026a, Section 4.3 Zero-shot classification].

Whether image and report match can also be tested by search. A model receives a report and ranks all scans of the test set, or it receives a scan and ranks all reports. R@5 is the share of cases in which the right partner is among the first five. Four teams have measured it for COLIPRI on CT-RATE.

| Test by the authors of                     |           Scans |                    From report to scan |                    From scan to report |
|:-------------------------------------------|----------------:|---------------------------------------:|---------------------------------------:|
| COLIPRI, final version (Wald et al. 2025b) | 1,493 and 1,551 | 0.351 [Wald et al. 2025b, Table 0.D.5] | 0.291 [Wald et al. 2025b, Table 0.D.5] |
| JECT (Ko et al. 2026)                      |           1,564 |      0.287 [Ko et al. 2026, Table S14] |      0.219 [Ko et al. 2026, Table S14] |
| FlexiCT (Li et al. 2026a)                  |      not stated |                                      – |     0.199 [Li et al. 2026a, Table S22] |
| ULTRA (Yu et al. 2026)                     |           1,564 |        0.458 [Yu et al. 2026, Table 2] |        0.468 [Yu et al. 2026, Table 2] |

In the first row, equal reports were removed only for the search from report to scan [Wald et al. 2025b, Table 0.D.5]. Two values can be compared only for the same direction. The 0.351 from COLIPRI’s paper and the 0.219 from the test of JECT, for example, answer two different questions. Within one direction, these two tests differ by 0.06 to 0.07.

The larger disagreement is between the other teams. FlexiCT’s paper does not name the direction beside its value. We place it as ULTRA’s authors do, from scan to report [Yu et al. 2026, C.3 Baseline Reproduction]. In this direction, the results of JECT’s and FlexiCT’s authors are close to each other, and that of ULTRA’s authors is more than twice as high. COLIPRI’s own value lies between them.

Between JECT and ULTRA, the number of scans does not explain this. Their authors searched among equally many and differ by 0.17 and 0.25. Among all 3,039 volumes, where more wrong partners compete, and with only the findings section of the reports, ULTRA’s authors still found 0.377 from report to scan [Yu et al. 2026, C.3 Baseline Reproduction]. The treatment of equal reports does not explain it either. JECT’s authors counted an equal report as right [Ko et al. 2026, S3.4 Alignment and retrieval], which can only raise a value, and ULTRA’s authors accepted only the report of the same scan [Yu et al. 2026, C.1 Evaluation Metrics].

COLIPRI is not the only case. JECT’s and ULTRA’s authors also differ from scan to report on the encoder Pillar-0, with 0.084 [Ko et al. 2026, Table S14] and 0.233 [Yu et al. 2026, Table 2], and on Jolia, with 0.033 [Ko et al. 2026, Table S14] and 0.065 [Yu et al. 2026, Table 2]. For Jolia, ULTRA’s authors used only the vector for the whole scan [Yu et al. 2026, C.3 Baseline Reproduction], and JECT’s paper does not say what it used.

On other encoders the teams agree. For CT-CLIP they found 0.050 [Ko et al. 2026, Table S14] (JECT), 0.039 [Li et al. 2026a, Table S22] (FlexiCT), and 0.049 [Yu et al. 2026, Table 2] (ULTRA), and for the encoder SPECTRE 0.152 [Li et al. 2026a, Table S22] (FlexiCT) and 0.153 [Yu et al. 2026, Table 2] (ULTRA). The tests thus disagree on several encoders and not on all. The papers do not show why, and we cannot say which values are right.

A low zero-shot score does not show that an encoder misses a finding. The information may be present in the features and not match the sentence.

**To remember.** Ask for the exact sentences behind a zero-shot score, and for the direction of the search behind an R@5. Without them, the value cannot be compared with another.

### Probes on fixed features

A probe asks what the features contain. The encoder is not changed. A small classifier is trained on its features with the labels of the training part, and tested on the test set. In the simplest form, the linear probe, the score for each finding is a weighted sum of the features.

Probes differ in what they may read and in how much they can calculate.

- **Linear probe on one vector.** The features of all tokens are first reduced to one vector for the scan. The authors of Jolia test other encoders in this way [Khlaut et al. 2026a, Table 1]. For Jolia itself, they add the vector of the organ to which the finding belongs [Khlaut et al. 2026a, Section 3.3 Evaluation Protocol]. Without this vector, its AUROC on CT-RATE is 0.862 [Khlaut et al. 2026a, Table 2] instead of 0.864.
- **Several probes, of which the best is kept.** COLIPRI’s authors train probes with different learning rates and different ways of combining the tokens [Wald et al. 2025b, Section 5.1 Classification probes], some of which are not linear. Most encoders then reach more than 0.80, where the original papers had reported about 0.75 [Wald et al. 2025b, Section 5.1 Classification probes].
- **Probe with attention.** VoxelFM’s authors use a small transformer that can look at all tokens [Moreno-Aguado et al. 2026, Section 2.1 Classification]. It can find a small lesion that an average over all tokens would hide.

A stronger probe usually gives a higher score for the same features. It also needs labels from the data set itself, so its result cannot be compared with a zero-shot score.

**The same weights in four probes.** CT-CLIP reaches 0.763 [Khlaut et al. 2026a, Table 1] with the linear probe of Jolia’s authors, 0.770 [Ko et al. 2026, Table S12] with that of the authors of JECT, a further encoder, 0.612 [Wald et al. 2025b, Table 1] with the probes of COLIPRI’s authors, and 0.574 [Moreno-Aguado et al. 2026, Table 1] with the attention probe of VoxelFM’s authors. With two sentences and without a trained classifier, most teams find 0.73 (Figure 1). A trained classifier should not fall so far below an untrained comparison, and stronger probes should not be worse than a linear one. For the two low values, the likely cause lies in the test and not in the encoder. COLIPRI’s authors themselves name a possible fault in the configuration [Wald et al. 2025b, Section 5.1 Classification probes]. An encoder has to receive its scans exactly as in its training, with the same spacing, range of values, and orientation (see Lecture 1.1), and a foreign team can easily miss one of them.

Fine-tuning and generated answers

In the two remaining protocols, more than the encoder is judged.

In fine-tuning, the weights of the encoder are trained further on the labels. The authors of CT-CLIP did this with and without an additional layer for classification [Hamamci et al. 2024b, Finetuning CT-CLIP for multi-abnormality detection]. The version without one, VocabFine, reached an AUROC of 0.756 against 0.731 before [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’]. Better results on familiar data can cost some generality. In a study of ordinary photographs, fine-tuning was on average 2% more accurate than a linear probe on familiar data and 7% less accurate on shifted data [Kumar et al. 2022, Abstract].

A language model with an encoder can be asked, “Is there a pericardial effusion?” It answers yes or no. NV-Reason-CT is tested in this way, after it has written down its reasoning [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’]. An answer without a score has no AUROC. For that measure its authors switch the reasoning off and compare the probabilities of the words Yes and No [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’]. The F1 and the AUROC of this model thus describe two modes of operation. Its training also contained questions made from labels of CT-RATE [Myronenko et al. 2026, Section 4.2 Data Curation], so it belongs with the models that have seen labels.

**To remember.** Ask whether labels of the test data set were used anywhere in the training, even if the model has no classifier.

**To remember.** Compare encoders within one protocol, tested by one team. If a trained probe scores below the zero-shot result of the same encoder, suspect the test before you blame the encoder.

## 3. Thresholds and averages of F1

**In short.** AUROC judges an order, and F1 judges answers. To obtain answers someone has to choose a threshold, and to obtain one number for 18 findings someone has to choose an average. Papers make both choices differently. In our calculation, a classifier with an AUROC of 0.73 receives an F1 between 0.20 and 0.78 without any change to its scores. F1 values from two papers can be compared only if both choices agree.

CT-CLIP has a zero-shot F1 of 0.707 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’] in its authors’ own test and of 0.398 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’] in the test of NV-Reason-CT. The first is a weighted F1 and the second a macro F1, and the thresholds differ as well. The AUROC is 0.73 in both. Nothing is wrong with either number. The following calculation shows how such a gap arises.

### One rare finding

Take 1,000 scans and the finding “pericardial effusion”, which 74 of them have. The classifier has an AUROC of 0.73, like CT-CLIP. For this calculation its scores are constructed: they follow the two curves of Figure 2. We first place the threshold where sensitivity and specificity are equal, which in this model is the point of the ROC curve nearest to the upper left corner. We call it the *corner*. Both rates are then 67%.

The classifier finds 50 of the 74 effusions and misses 25, with rounding. Among the 926 scans without an effusion it raises 308 false alarms. Its precision is therefore 14%, and its positive F1 is 0.23.

> **Calculation.** Pericardial effusion, corner of the ROC curve: AUROC 0.73 gives sensitivity = specificity = 0.6676; Of 1,000 scans, 74.4 have the finding: 0.6676 × 74.4 = 49.7 found, 24.7 missed; Without the finding: 925.6. False alarms: 0.3324 × 925.6 = 307.7; Precision: 49.7 ÷ (49.7 + 307.7) = 0.139; Positive F1: 2 × 49.7 ÷ (2 × 49.7 + 307.7 + 24.7) = 0.230

Now look at the same answers from the other side. The classifier says “no” correctly for 618 scans, and the negative F1 is 0.79. The weighted F1 gives 93% of the weight to this value, and the result is 0.75. A reader who sees “F1 = 0.75” may think of a useful detector of effusions. A reader who sees “F1 = 0.23” may think of a useless one. Both read about the same 1,000 answers.

> **Calculation.** Negative and weighted F1 of the same answers: Correct “no”: 0.6676 × 925.6 = 617.9; Negative F1: 2 × 617.9 ÷ (2 × 617.9 + 307.7 + 24.7) = 0.788; Weighted F1: 0.0744 × 0.230 + 0.9256 × 0.788 = 0.747

If half of the scans had an effusion, the positive F1 of the same classifier at the same threshold would be 0.67. The classifier would be no better. More scans could give a correct alarm, and fewer could give a false one.

> **Calculation.** The same classifier when half of the scans have the finding: Of 1,000 scans, 500 have it: 333.8 found, 166.2 missed, 166.2 false alarms; Precision and positive F1: 0.668

The third choice is the threshold itself. If the scores are turned into correct probabilities, a natural rule is to say “yes” above 0.5. For a rare finding and a moderate classifier, hardly any scan reaches this value. The classifier now finds one effusion in about 150, and the positive F1 falls to 0.01. The weighted F1 *rises* to 0.89, because “no” is right in 93% of the scans. For the common finding “lung nodule” the threshold matters little, and the positive F1 is 0.64 or 0.61.

> **Calculation.** Pericardial effusion, probability of 0.5 as threshold: Sensitivity 0.007: 0.5 of 74.4 scans found; Specificity 0.9996: 0.4 false alarms; Positive F1 0.013, negative F1 0.961, weighted F1 0.891

> **Calculation.** Lung nodule, 44.78% of the scans: Corner: precision 0.620, positive F1 0.643, weighted F1 0.668; Probability 0.5: sensitivity 0.576, positive F1 0.611, weighted F1 0.669

**To remember.** For a rare finding, a high weighted F1 can come from a classifier that never reports it. Look at the positive F1, together with the prevalence.

### Eighteen findings

Figure 3 repeats the calculation for all 18 findings of CT-RATE. Each has its real share of positive scans, and each is given the same AUROC of 0.73.

**Figure 3.** F1 of a classifier with an AUROC of 0.73 for every finding, sorted by the share of positive scans. At the corner, the mean of the positive F1 is 0.41 and that of the weighted F1 is 0.71. *Try:* change the threshold to a probability of 0.5. The first mean falls to 0.20, and the second rises to 0.78. *Simplified:* the scores are constructed as in Figure 2, and in a real model the AUROC differs from finding to finding.

| Threshold                            | Macro F1 | Weighted F1 |
|:-------------------------------------|---------:|------------:|
| Corner of the ROC curve              |     0.41 |        0.71 |
| Probability of 0.5                   |     0.20 |        0.78 |
| Highest positive F1 for each finding |     0.42 |        0.75 |

The scores are the same in all six cells, and the results run from 0.20 to 0.78. The first row resembles CT-CLIP. Our 0.71 lies near the published 0.707, which is a weighted F1 at a threshold chosen separately for each finding [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’]. Our 0.41 lies near the F1 of 0.427 [Li et al. 2026a, Table S21] that the authors of FlexiCT found for CT-CLIP, also with thresholds near the upper left corner [Li et al. 2026a, S0.18 VLM inference configuration, ‘Zero-shot classification’]. Their paper contradicts itself about the average. It names macro-averaged F1 in a caption [Li et al. 2026a, Figure 6] and a weighted F1 in the methods [Li et al. 2026a, Section 4.6 Evaluation protocols]. The value is far too low for the weighted F1 of our definition, so we read it as a positive F1.

> **Calculation.** Mean over the 18 findings, each with AUROC 0.73 and its own share of positive scans: Corner: positive F1 0.407, weighted F1 0.709, precision 0.311; Probability 0.5: positive F1 0.196, weighted F1 0.784; Threshold with the highest positive F1: 0.421, weighted F1 0.752

The 0.398 of NV-Reason-CT’s test is close as well, although its threshold was a fixed 0.5 of the zero-shot score [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’]. That score is not a correct probability, so its 0.5 need not lie near ours. The calculation therefore explains the gap in size and does not reproduce every value.

A better classifier does not remove the ambiguity. With an AUROC of 0.87, close to the best published probes, the macro F1 is 0.55 at the corner and 0.52 at a probability of 0.5, and the weighted F1 is 0.81 and 0.86. The two averages must not be set against each other: the weighted F1 of the weak classifier, 0.78, exceeds the macro F1 of the strong one, 0.59 at best.

> **Calculation.** The same with AUROC 0.87: Corner: positive F1 0.548, weighted F1 0.810; Probability 0.5: positive F1 0.521, weighted F1 0.859; Highest positive F1: 0.590

A real case confirms the size of the effect. For NV-Reason-CT on RAD-ChestCT, its authors report a macro F1 of 0.531 and a weighted F1 of 0.738 [Myronenko et al. 2026, Section 5.3 RAD-ChestCT dataset evaluation, ‘5.3.1 RAD-ChestCT abnormality classification’] for the same answers.

**To remember.** A higher F1 need not come from a better model. In our calculation, the weighted F1 of a weak classifier exceeds the macro F1 of a strong one, so ask first which average is meant.

### Answers without the scan

What would a program achieve that never opens the scan? If it always says “no”, its positive F1 is 0, its weighted F1 is 0.73, and it is right in 81% of all cases. If it always says “yes”, its positive F1 is 0.31. This is more than the 0.20 of the classifier with an AUROC of 0.73 at a probability of 0.5, although that classifier has learned something and the program has not.

> **Calculation.** Answers that ignore the scan, mean over the 18 findings: Always no: positive F1 0, weighted F1 2(1 − π)²/(2 − π), mean 0.725, accuracy 0.807; Always yes: positive F1 2π/(1 + π), mean 0.310

Every F1 on CT-RATE should be read against these values. A weighted F1 of 0.71 lies *below* that of the constant “no”. This does not make CT-CLIP useless, because its threshold was chosen to find the findings. It shows that the weighted F1 is a poor measure of whether it does.

**To remember.** Before you interpret an F1, calculate what a constant answer achieves on the same scans.

### Conventions in the papers

The papers differ in all the choices that we have varied. CT-CLIP’s authors used the upper left point of the ROC curve [Hamamci et al. 2024b, Benchmarking the CT-CLIP models for multi-abnormality detection]. Those of Rad-VL-JEPA chose for each finding the threshold with the highest positive F1 [Wang et al. 2026d, A.2 Answer Banks and Finding Calibration, ‘Finding-specific threshold calibration’] on training data. Those of NV-Reason-CT fix it at 0.5. They describe their own comparison as one of protocols, and not as a ranking [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’].

Some test sets also change the prevalence. The authors of the Merlin model balanced their test, with as many scans with a finding as without it [Blankemeier et al. 2024, Section 4.4 Non-Adapted Tasks], and reached, on abdominal scans of their own hospital, an F1 of 0.741 in the mean over 30 findings [Blankemeier et al. 2024, Section 2.1 Zero-shot Findings Classification]. As the example of the effusion showed, such a value cannot be set beside an F1 on CT-RATE, where the average finding is present in 19% of the scans. A radiologist’s daily work is not balanced either.

**To remember.** F1 values from two papers are comparable only if threshold, average, and test set are the same. If the threshold or the average is not stated, compare the AUROC instead, provided that the test set and the protocol are the same.

F1 of generated reports

The macro F1 is also used for systems that write a report. The labeller of CT-RATE reads the generated report and the report of the radiologist, and the two lists of 18 labels are compared. We call this CE-F1. No threshold can be chosen afterwards, since the report either mentions the finding or does not.

CE-F1 and the F1 of a classifier therefore measure two abilities of a system, even when the labels and the average agree. NV-Reason-CT reaches 0.614 when it is asked about each finding, and 0.592 with its reports [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘5.1.2 CT-RATE report generation’]. Its authors warn against exchanging the two. CE-F1 also inherits the errors of the labeller twice, once for each report. A finding that is wrongly denied and one that is left out count alike [Li et al. 2026b, Section 4.4 Analysis, ‘False negations in existing metrics’], which Lecture 3.3 takes up. Lecture 4.4 discusses the measures for reports, and shows that a part of such a score can be reached without the scan.

**To remember.** Do not place the F1 of a report beside the F1 of a classifier. The first tests what a system writes, and the second what it answers when asked.

#### The model behind the figures (research level)

Our classifier assumes that the scores of scans without the finding follow a normal distribution with mean 0, and those of scans with it a normal distribution with mean $\delta$, both with standard deviation 1. The difference of two such scores is normal with mean $\delta$ and variance 2, so

$$
\mathrm{AUROC} = \Phi\!\left(\frac{\delta}{\sqrt{2}}\right), \qquad \delta = \sqrt{2}\,\Phi^{-1}(\mathrm{AUROC}),
$$

where $\Phi$ is the cumulative standard normal distribution. An AUROC of 0.73 corresponds to $\delta = 0.87$, and one of 0.87 to 1.59. The three thresholds of the table follow from it.

> **Calculation.** Distance between the two curves of scores: AUROC 0.73: 1.414 × 0.613 = 0.867; AUROC 0.87: 1.414 × 1.126 = 1.593

- **Corner.** By symmetry, sensitivity and specificity are equal at $t = \delta/2$, and both are $\Phi(\delta/2)$. The prevalence does not enter.
- **Probability of 0.5.** By Bayes’ rule, the probability of the finding at score $s$ equals 0.5 at $t = \delta/2 + \ln\!\big((1-\pi)/\pi\big)/\delta$. The second term is large when the finding is rare and when $\delta$ is small. This is why the weak classifier falls silent.
- **Highest positive F1.** If the best possible F1 is $F^{*}$, one should say “yes” when the probability is at least $F^{*}/2$ [Lipton et al. 2014, Section 4 Optimal Decision Regions for F1 Maximization]. For the pericardial effusion this is a probability of about 0.13 instead of 0.5.

Scores of real models are skewed, and the two groups differ in width. The corner then no longer has equal sensitivity and specificity, and all values shift. Two directions remain, because they follow from the counts: at fixed sensitivity and specificity a rarer finding has a lower positive F1, and the negative F1 exceeds the positive one as long as there are more correct “no” than correct “yes” answers. The effect of the threshold has no fixed direction. In our model with an AUROC of 0.92, the change from the corner to a probability of 0.5 raises the macro F1 from 0.63 to 0.65.

**To remember.** If the scores are correct probabilities, the threshold that maximises F1 is half of the F1 that can be reached. For an imperfect classifier, a fixed 0.5 is therefore usually too strict when the goal is the positive F1.

## 4. Uncertainty and comparison

**In short.** A test set is a sample of patients, and another sample would give another score. For the mean over 18 findings on CT-RATE, we calculate an uncertainty between 0.005 and 0.01 if the errors of the findings are independent, and more if they are correlated. For a single rare finding it is 0.03 to 0.05. Two models should be compared on the same patients, because the difference between them is then usually known more exactly than from two separate samples. If training is repeated, the score changes as well, and the interval of one trained model does not contain this change.

If two papers report 0.86 and 0.87, is the second model better? The answer requires the size of the differences that arise by chance.

### The patient as the unit

An AUROC is a share of pairs, each consisting of a scan with the finding and one without. Its uncertainty depends mainly on the smaller group. A 95% confidence interval describes it. If the test were repeated with new patients many times, 95% of such intervals would contain the true value.

For an AUROC of 0.87 on 3,002 volumes, a formula from statistics gives ±0.03 for the pericardial effusion, which is present in 223 volumes, and ±0.013 for the nodule, present in 1,344. The mean over the 18 findings is more certain, ±0.005, if their errors are independent.

> **Calculation.** 95% interval of an AUROC of 0.87, formula of Hanley and McNeil: Pericardial effusion, 223 of 3,002: 1.96 × 0.0155 = 0.030; Lung nodule, 1,344 of 3,002: 1.96 × 0.0069 = 0.013; Mean of 18 findings with independent errors: 0.0052

The formula counts volumes. But 3,002 volumes come from 1,304 patients, 2.3 for each on average. Two volumes of one examination show the same body at the same moment and carry the same labels. If the model fails on one, it will probably fail on the other. The second volume thus adds little information. If we count patients instead, the intervals become wider by up to a half: ±0.046 for the effusion, ±0.02 for the nodule, and ±0.008 for the mean. Figure 4 shows both counts.

> **Calculation.** The same, counted by patient: Pericardial effusion, 97 of 1,304: 0.046; Lung nodule, 584 of 1,304: 0.020; Mean of 18 findings: 0.0079; Ratio: √(3,002 ÷ 1,304) = 1.52

**Figure 4.** 95% intervals of an AUROC of 0.87 on CT-RATE, for each finding and for the mean. For rare findings the interval is several times as wide as for the mean. *Try:* count patients instead of volumes. *Simplified:* the intervals come from a formula that is cautious for rare findings, and the interval of the mean assumes that the errors of the findings are independent.

A measured interval agrees with this size. For an AUROC of 0.862, COLIPRI’s authors give 0.857 to 0.868 [Wald et al. 2025b, Table 1]. They used the bootstrap. It draws a new test set of the same size from the old one, with replacement, calculates the score, and repeats this many times. The spread of the results estimates the uncertainty, without a formula. What has to be drawn is the *patient*, with all his or her volumes. If volumes are drawn one by one, the bootstrap treats copies as evidence, and the interval becomes too narrow.

**One patient, two volumes.** Suppose that the constructed scan is stored twice, in a soft and in a sharp reconstruction. The nodule of 6 mm is the same nodule, and the radiologist wrote one report. In the count of 3,002 volumes, this patient contributes two positive cases of “pericardial effusion”. If the model misses the thin rim of fluid, it is charged twice, and an analysis by volume regards this as two independent failures.

**To remember.** Ask for the number of patients with the finding, and not for the number of scans. With about 100 such patients, an AUROC near 0.87 is uncertain by about 0.05, and with fewer by more.

### Two models on the same patients

Two intervals that overlap do not show that two models are equal. Most of the uncertainty of a score comes from the choice of patients: some samples are easy and others hard. If both models are tested on the *same* patients, a hard sample lowers both scores, and the difference between them changes less. How much less depends on whether both models fail on the same scans. With a correlation of 0.9 between two equally uncertain scores, the interval of the difference is less than half as wide as that of one score. With 0.5 it is equally wide .

> **Calculation.** Width of the interval of a difference, relative to one score: √(2 × (1 − ρ)) for equal uncertainty and the correlation ρ; ρ = 0.9: 0.45; ρ = 0.5: 1.00; ρ = 0: 1.41

A *paired* comparison uses this. In each repetition of the bootstrap, the same patients are drawn for both models, and the difference is calculated. The interval of this difference is the result.

LightAlign gives an example on CT-RATE. This method connects an image encoder and a language model that were trained separately, by means of a few pairs of scans and reports (see Lecture 1.2 §6). With 1,600 pairs it reached an AUROC of 0.809, and a classifier trained directly on the same images 0.806 [Sun et al. 2026, Appendix F Ablations and robustness, ‘Alignment outperforms direct supervision on the pai…]. Each score alone is uncertain by about ±0.006 to ±0.009, so the two intervals overlap almost completely. The paired interval of the difference is +0.001 to +0.005 [Sun et al. 2026, Appendix F Ablations and robustness, ‘Alignment outperforms direct supervision on the pai…]. It excludes zero. The advantage at this number of pairs is therefore unlikely to be an accident of the patients, and it is also very small. It depends on the number of pairs: it is 0.026 to 0.033 with 100 pairs [Sun et al. 2026, Appendix F Ablations and robustness, ‘Alignment outperforms direct supervision on the pai…], and none is left when the classifier learns from all 5,994 training scans [Sun et al. 2026, Appendix F Ablations and robustness, ‘Alignment outperforms direct supervision on the pai…]. A paired test answers the first question. Whether three thousandths matter is a second question, which no test answers.

> **Calculation.** 95% interval of a mean AUROC of 0.81, findings independent: 3,002 volumes: ±0.006; 1,304 patients: ±0.009

A larger difference shows the same method at work. JECT’s authors give the lead of their encoder over the best other one, Pillar-0, in a linear probe as 0.026, with an interval from 0.021 to 0.031 [Ko et al. 2026, Section 4.4 Scaling the recipe, ‘Classification and transfer’].

Such paired intervals, and related permutation tests, are still the exception. In the comparisons between papers of §6 they are impossible, because the answers for each patient are not published.

**To remember.** To claim that one model is better, report the interval of the difference on the same patients. The publication of the scores for each scan would allow others to do so.

### Repeated training

The test set is one source of chance. The training is another. The initial weights, the order of the data, and the random crops change from run to run, and so does the final model. A study of common learning tasks found the choice of data to be the largest source of variance, and the variance from the initial weights to be less than half as large [Bouthillier et al. 2021, Section 2.2 Empirical evaluation of variance in benchmarks, ‘Variance in the learning pro…]. Neither is negligible.

A small standard deviation over several runs can mislead. Jolia’s authors report 76.28 ± 0.03 [Khlaut et al. 2026a, Table 1] for the probe of CT-CLIP, on a scale to 100, which is 0.7628 ± 0.0003 in our form. The ± refers to the training of the *probe*, which was repeated five times on fixed features. It contains neither the choice of patients, which is more than ten times as large, nor a new training of the encoder. Before you use a ±, find out what was repeated.

The bootstrap has the same limit in the other direction. It describes one trained model. It cannot say whether the *method* would win again with new initial weights. For large encoders a second training is expensive. JECT’s authors repeated it for three of their variants, and the results of the probes moved by less than 0.004 [Ko et al. 2026, S3.1 Statistics]. This is of the same size as the advantage of LightAlign above.

**To remember.** An interval covers only what was varied to obtain it. Patients, probe, and encoder are three sources, and a claim about a method needs all three. Whether a difference is large enough to matter is a further question, which no interval answers.

#### Formulas for the intervals (research level)

For $n_1$ scans with the finding and $n_0$ without, the variance of an AUROC $A$ is estimated by the formula of Hanley and McNeil (1982),

$$
\mathrm{SE}^2 = \frac{A(1-A) + (n_1-1)(Q_1 - A^2) + (n_0-1)(Q_2 - A^2)}{n_1 n_0},
$$

with

$$
Q_1 = \frac{A}{2-A}, \qquad Q_2 = \frac{2A^2}{1+A}.
$$

The interval is $A \pm 1.96\,\mathrm{SE}$. For a rare finding, $n_1$ determines the result almost alone. The formula assumes a particular shape of the scores. In a simulation with our normal curves, the true spread was about a quarter smaller for the effusion (±0.024 instead of ±0.030) and nearly equal for the nodule. The formula is therefore cautious here.

For the mean of 18 findings we added the variances as if the findings were independent. If findings occur together in the same patients, their errors can be correlated. Positive correlation widens the interval, and the ±0.005 is then too small.

If a patient contributes $m$ volumes on average and the errors within a patient have the correlation $\rho$, the variance grows by about the design effect $1 + (m-1)\rho$. For CT-RATE, $m$ is 2.3. With identical volumes, $\rho = 1$, the interval grows by a factor of 1.52, which is the step from volumes to patients in Figure 4.

> **Calculation.** Factor for several volumes of one patient: Mean number: 3,002 ÷ 1,304 = 2.30; Identical volumes: 1 + (2.30 − 1) × 1 = 2.30, width × √2.30 = 1.52

LightAlign permits a check. Its authors drew whole patients, and they give the interval of another difference, the lead of their method over CT-CLIP with 200 pairs, for all 3,002 volumes, 0.014 to 0.028, and for one volume of each patient, 0.015 to 0.031 [Sun et al. 2026, Table S11]. The additional volumes shorten the interval by about a tenth. Independent volumes would have shortened it by a third. Counting patients is thus probably nearer to the truth than counting volumes. The published limits are rounded, so the ratio can lie between 1.0 and 1.3. The correlation $\rho$ itself is not reported for any encoder that we examined.

> **Calculation.** Widths of the published intervals for 200 pairs: 3,002 volumes: 0.028 − 0.014 = 0.014; 1,293 volumes, one for each patient: 0.031 − 0.015 = 0.016; Independent volumes would give a ratio of √(3,002 ÷ 1,293) = 1.52, and 0.016 ÷ 0.014 = 1.14

**To remember.** Before you trust a formula for an interval, look at what it treats as independent. If volumes of one patient, or findings that occur together, are counted as independent, the interval can be too narrow.

## 5. Leakage and choices on the test set

**In short.** A test is fair only if nothing about it was known during training and design. Leakage means that information from the test has reached the model. The direct form, the same patient in training and test, is avoided in CT-RATE. The indirect form is common: sentences, thresholds, or classifiers are chosen by their results on the test set. Because CT-RATE has no separate test part, the same scans often serve for both. By our estimate, the gain by chance from one such choice is small, but it can be as large as the differences between the best models.

Leakage has been defined as a relation between input and answer that arises from the way in which the data were collected or prepared [Kapoor and Narayanan 2022, Section 2.1 Data leakage causes irreproducible results]. It will not be present for the next patient, and so the score is too high. We consider three forms, from the most obvious to the least.

### Patients in both parts

If two scans of one patient lie on both sides, the model can recognise the patient instead of the disease. Old scars, a pacemaker, and the shape of the ribs return in every scan, and so do the findings. The division therefore has to be made by patient, not by scan or by examination. CT-RATE’s own division does so [Myronenko et al. 2026, Section 4.1 Datasets].

The error usually returns later, when somebody divides the *training part* again to choose settings. A division by volume then puts two reconstructions of one examination on both sides, and the internal test rewards memory.

**To remember.** Divide by patient, each time that you divide.

### Selection on the test set

Suppose that seven sentences are equally good, and you test all seven on the test set. By chance one of them scores highest, and if you report this one, your number is too high although no patient was seen in training. CT-CLIP’s authors tested seven kinds of sentences [Hamamci et al. 2024b, Surpassing supervised levels with CT-CLIP’s zero-shot multi-abnormality detection] and kept the best for all further experiments. The paper does not say on which scans. They may have been scans of the training part. The paper describes only the test sets for its evaluation, however, so we assume here that one of them was used. Another team states such a choice openly: for their test on the Merlin data set, the authors of NV-Reason-CT write that their question was selected on the same test scans [Myronenko et al. 2026, Section 5.2 Merlin dataset evaluation, ‘5.2.1 Merlin abnormality classification’]. If the seven were in truth equal, and if their errors were independent, the best would lie about 0.007 above the common value. In fact all seven were judged on the same patients, which makes their errors similar and the gain smaller. The value is thus a rough estimate of the effect of chance. If the errors of the findings are correlated, the mean is less certain (§4), and the effect is larger.

> **Calculation.** Best of seven equal sentences: The largest of seven independent normal values lies on average 1.35 standard errors above the mean; Standard error for AUROC 0.73, 1,304 patients: 0.0052; 1.35 × 0.0052 = 0.007

CT-CLIP’s authors also chose their thresholds with a tenth of each test set [Hamamci et al. 2024b, Benchmarking the CT-CLIP models for multi-abnormality detection]. The paper does not say whether these scans were left out when the scores were calculated. We simulated the case in which they were not. The macro F1 and the weighted F1 came out too high by 0.001 to 0.004. The excess is small because nine tenths of the scored scans played no part in the choice. If the same 300 scans served for the choice and for the score, the macro F1 would be too high by about 0.03.

> **Calculation.** Threshold chosen on 300 of the 3,002 scored volumes: Simulation with 400 repetitions, AUROC 0.73 and 0.87; Excess of the mean F1 over its value on new scans: 0.0014 to 0.0035

Choices also occur in the training of an encoder. ULTRA’s authors chose the training step of their encoder on the 1,564 scans of the test set [Yu et al. 2026, Section 4.1 Training and Evaluation Datasets], and tested also on four other data sets. The same happens in probes. The authors of Jolia 2 state openly that the learning rate of the probe on CT-RATE was selected on the test set, for every model [Khlaut et al. 2026b, Table 6]. They also report the best of several ways of combining the features [Khlaut et al. 2026b, Appendix D Finding classification]. All models receive the same treatment, so their order is less affected than the level of their scores. VoxelFM’s authors show the alternative. They set aside 20% of the training part for the choice of the training step [Moreno-Aguado et al. 2026, Section 4.4 Model Selection] and used the test set for the final results.

The more often a public test set is used, the more a field adapts to it as a whole. Every published idea that survived on CT-RATE did so on the same 1,304 patients. No single paper can correct this. The protection is a test on patients who played no part in the choices, best from a second data set.

**To remember.** Make every choice on a part of the training patients, including the sentence, the threshold, and the learning rate. By our estimate, chance in one choice on all 3,002 scans of this test set adds about 0.01 or less, but the differences among the best encoders are often no larger. If only one of two models may choose its sentence, its advantage can be much larger.

### Knowledge from pretraining

Large encoders are trained on collections that others have assembled. Whether scans of a test set were among them is not always clear. Overlap in the *kind* of data is certain. Jolia, CT-CLIP, and COLIPRI were all trained with CT-RATE [Khlaut et al. 2026a, Appendix C Baseline Comparison, ‘Pretraining-data comparison’], and the Merlin model was not. A test on CT-RATE is therefore *internal* for the first three. They know the scanner, the hospital, and the style of its reports. For the Merlin model, which was trained on scans of the abdomen in another country, it is external. If a table lists them together, it compares models and familiarity at once.

This is no leakage in the strict sense, as long as the patients differ. It is a reason to ask for a second hospital. §6 shows how much is lost there.

**To remember.** Mark in every table which models were trained on data from the hospital of the test, and which had settings chosen on the test scans. A clean division of patients excludes neither.

## 6. Published results

**In short.** We collected the published results on CT-RATE for four encoders and arranged them by test. Within a row, one team tested all models on the same scans, although some values are doubtful and the sentences may suit one model better than another. Between rows, the scores cannot be compared. COLIPRI is above the Merlin model in every test on CT-RATE that includes both. The order of CT-CLIP and the Merlin model reverses between the zero-shot tests and the probes, although part of the difference with sentences comes from the choice of the sentences. All four encoders lose on scans from another hospital, with one exception: the Merlin model, for which both hospitals are foreign, does not lose when it is tested with sentences.

### Four encoders in ten tests

The table contains only published weights and only papers whose text or intervals show that the authors ran the test themselves. Each row is one test by one team on the same scans. The sentences are not always the same within a row. The authors of ORGANIC-3D gave each model its own published sentences [Liu et al. 2026b, Section 4.2 Implementation details and baselines, ‘Baselines’], those of NV-Reason-CT also used different ones for each model, and those of JECT gave all models one pair of sentences [Ko et al. 2026, Table S13]. Its wording is that of CT-CLIP, although the paper does not name its origin. ULTRA’s authors also used one set of sentences for all, which they took from a further encoder [Yu et al. 2026, C.2 Classification Prompts]. For Jolia, the authors of NV-Reason-CT and of ULTRA read only its vector for the whole scan, and not those for single organs. A dash means that the team did not test the model.

| Test                       |       Scans | CT-CLIP | Merlin model | COLIPRI | Jolia |
|:---------------------------|------------:|--------:|-------------:|--------:|------:|
| **Zero-shot**              |             |         |              |         |       |
| NV-Reason-CT               |       3,002 |   0.733 |        0.662 |   0.816 | 0.699 |
| ORGANIC-3D                 |       3,002 |   0.732 |        0.589 |   0.822 | 0.753 |
| Jolia, mean of 8 sentences |       1,564 |   0.711 |        0.650 |   0.770 | 0.742 |
| JECT                       |       1,564 |   0.732 |        0.594 |   0.772 | 0.681 |
| FlexiCT                    |  not stated |   0.732 |            – |   0.787 |     – |
| ULTRA                      |       1,564 |   0.728 |            – |   0.805 | 0.672 |
| **Probe**                  |             |         |              |         |       |
| Jolia, linear              |       1,564 |   0.763 |        0.766 |   0.832 | 0.864 |
| JECT, linear               |       1,544 |   0.770 |        0.790 |   0.841 | 0.829 |
| VoxelFM, attention         |       3,039 |   0.574 |        0.798 |       – |     – |
| COLIPRI, best of several   | about 1,560 |   0.612 |        0.826 |   0.862 |     – |

**CT-CLIP and the Merlin model.** In all four zero-shot tests with both, CT-CLIP is better, by 0.06 to 0.14. In all four probes, the Merlin model is ahead, by up to 0.22. The two large leads rest on the low values of CT-CLIP that §2 found doubtful. JECT’s authors tested nearly the same scans in both ways: CT-CLIP leads by 0.14 with sentences and trails by 0.02 with a linear probe.

> **Calculation.** AUROC of the Merlin model minus that of CT-CLIP: Sentences: 0.662 − 0.733 = −0.071, 0.589 − 0.732 = −0.143, 0.650 − 0.711 = −0.061, 0.594 − 0.732 = −0.138; Probes: 0.766 − 0.763 = 0.003, 0.790 − 0.770 = 0.020, 0.798 − 0.574 = 0.224, 0.826 − 0.612 = 0.214

This is no clean comparison of the encoders. JECT’s authors gave all models sentences with the wording of CT-CLIP’s. How much this can matter is seen in the test of NV-Reason-CT, where another pair of sentences raised the Merlin model by 0.07 (§2). CT-CLIP still led there, also by 0.07. The reversal thus returns with other sentences, but its size depends on them.

A possible explanation is that CT-CLIP learned from the reports of this hospital, and its text encoder knows their wording, whereas the Merlin model learned from reports on the abdomen in another country. Its features contain the findings of the chest, but the sentences do not reach them. This explanation is ours and fits the numbers. No study that we hold tested it.

Three observations follow from the other columns.

- **COLIPRI is above CT-CLIP and the Merlin model.** This is true with sentences and with probes, and COLIPRI’s own authors made only one of these tests.
- **Jolia is below COLIPRI in all zero-shot tests with short sentences.** This includes the test by Jolia’s authors. When they replaced the sentences by mean vectors of real reports, the two were level, with 0.791 for Jolia [Khlaut et al. 2026a, Table 16] and 0.786 for COLIPRI [Khlaut et al. 2026a, Table 16].
- **For Jolia against COLIPRI in a probe, the order is open.** Jolia’s authors find Jolia ahead by 0.03, and JECT’s authors find COLIPRI ahead by 0.01.

We do not know why the order changes. One possible cause applies to all such tests. A team knows its own model best and can choose fitting settings for it, whereas the others are run as they were published. Nobody has to act unfairly for this. Every row of the table comes from a team that presents a model of its own, and tested the others beside it.

Sources of the table

| Test                                           | CT-CLIP                                                                                       | Merlin model                                                                                                                    | COLIPRI                                                                                       | Jolia                                                                                         |
|:-----------------------------------------------|:----------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------|
| NV-Reason-CT (Myronenko et al. 2026)           | 0.7328 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’] | 0.6617, better of two pairs of sentences [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’] | 0.8161 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’] | 0.6986 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’] |
| ORGANIC-3D (Liu et al. 2026b)                  | 0.732 [Liu et al. 2026b, Table 1]                                                             | 0.589 [Liu et al. 2026b, Table 1]                                                                                               | 0.822 [Liu et al. 2026b, Table 1]                                                             | 0.753 [Liu et al. 2026b, Table 1], and 0.810 with mean vectors of reports                     |
| Jolia, 8 sentences (Khlaut et al. 2026a)       | 0.7107 [Khlaut et al. 2026a, Table 14]                                                        | 0.6502 [Khlaut et al. 2026a, Table 14]                                                                                          | 0.7698 [Khlaut et al. 2026a, Table 14]                                                        | 0.7418 [Khlaut et al. 2026a, Table 14]                                                        |
| JECT, zero-shot (Ko et al. 2026)               | 0.732 [Ko et al. 2026, Table S13]                                                             | 0.594 [Ko et al. 2026, Table S13]                                                                                               | 0.772 [Ko et al. 2026, Table S13]                                                             | 0.681 [Ko et al. 2026, Table S13]                                                             |
| FlexiCT (Li et al. 2026a)                      | 0.732 [Li et al. 2026a, Table S21]                                                            | –                                                                                                                               | 0.787 [Li et al. 2026a, Table S21]                                                            | –                                                                                             |
| ULTRA (Yu et al. 2026)                         | 0.7277 [Yu et al. 2026, Table 2]                                                              | –                                                                                                                               | 0.8053 [Yu et al. 2026, Table 2]                                                              | 0.6717 [Yu et al. 2026, Table 2]                                                              |
| Jolia, linear probe (Khlaut et al. 2026a)      | 0.7628 [Khlaut et al. 2026a, Table 1]                                                         | 0.7659 [Khlaut et al. 2026a, Table 1]                                                                                           | 0.8323 [Khlaut et al. 2026a, Table 1]                                                         | 0.8644 [Khlaut et al. 2026a, Table 1]                                                         |
| JECT, linear probe (Ko et al. 2026)            | 0.770 [Ko et al. 2026, Table S12]                                                             | 0.790 [Ko et al. 2026, Table S12]                                                                                               | 0.841 [Ko et al. 2026, Table S12]                                                             | 0.829 [Ko et al. 2026, Table S12]                                                             |
| VoxelFM, attention (Moreno-Aguado et al. 2026) | 0.574 [Moreno-Aguado et al. 2026, Table 1]                                                    | 0.798 [Moreno-Aguado et al. 2026, Table 1]                                                                                      | –                                                                                             | –                                                                                             |
| COLIPRI, several probes (Wald et al. 2025b)    | 0.6121 [Wald et al. 2025b, Table 1]                                                           | 0.8262 [Wald et al. 2025b, Table 1]                                                                                             | 0.8615 [Wald et al. 2025b, Table 1]                                                           | –                                                                                             |

The versions of COLIPRI differ. NV-Reason-CT tested the version trained with all three objectives, the last row shows the version without report generation, and the other papers do not state it. COLIPRI’s authors excluded scans of the head from the 1,564 examinations [Wald et al. 2025b, Table 0.D.5] in their test of retrieval, and we assume a similar number for the probe.

Two sources with sentences are left out of the table. The papers on fVLM and HLIP both list a model named Merlin with 0.728 on CT-RATE [Shui et al. 2025, Table 2]. In the first paper this is above CT-CLIP, with 0.704, against the order in our zero-shot rows. Neither paper says which weights were tested or who ran the test.

The study on CheapCT (§7) also gives probes, with 0.77 and 0.75 for CT-CLIP and 0.85 for COLIPRI [Liang et al. 2026b, Table 2]. They agree with the order of the table and are no row of it, because this probe reads features that were first reduced for a language model.

**To remember.** Before you take a value from a table, look for the version of the encoder that was tested and for the team that ran the test. If the paper does not state them, mark the value.

**To remember.** If the order of two encoders changes between sentences and probes, do not name a winner. Ask first whether the sentences suited both encoders.

### Models near the top

The highest published AUROCs on CT-RATE lie between 0.85 and 0.89, and most come from models that saw labels of CT-RATE. NV-Reason-CT, asked about each finding, reaches 0.871, VoxelFM with its attention probe 0.870 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’], and Jolia with a linear probe 0.864. The first number tests a system with a language model, the second an encoder without reports, and the third an encoder trained with reports. JECT reaches 0.875 before its alignment with reports [Ko et al. 2026, Table S12] and 0.887 after it [Ko et al. 2026, Table S12], both with a linear probe in the test of its own authors. FORA, a model for CT of the whole body, reaches 0.891 [Er et al. 2026, Section 2.2 Recognition performance exceeds existing CT models in every examination type], also in its authors’ test, and it was trained on scans from the network of hospitals to which CT-RATE belongs [Er et al. 2026, Section 2.2 Recognition performance exceeds existing CT models in every examination type]. Its authors excluded the patients of the test set from the training [Er et al. 2026, Section 2.2 Recognition performance exceeds existing CT models in every examination type]. ORGANIC-3D, an encoder that is aligned with reports organ by organ (see Lecture 1.2 §3), reaches 0.877 with sentences alone [Liu et al. 2026b, Table 1], also in its authors’ test. By §4, each has an uncertainty of about 0.005 to 0.01. NV-Reason-CT, VoxelFM, and Jolia have not been compared with each other on the same patients with a paired interval. We conclude that scores from different papers cannot put these approaches in an order. A paired test on the same patients could, as the interval of JECT’s authors in §4 shows.

Two results of *Jolia 2*, the successor of Jolia, look as if they belonged to this list, and they do not. Its authors report a mean AUROC of 0.889 against 0.859 for the next best model [Khlaut et al. 2026b, Section 4.2 Finding classification]. This is a mean over four test sets of chest and abdomen, and not a value for CT-RATE.

The same paper also gives 0.903 for Jolia 2 [Khlaut et al. 2026b, Table 2] and 0.869 for Jolia [Khlaut et al. 2026b, Table 2] on CT-RATE. These values come from a test of transfer between hospitals, whose probe was trained and tested with the authors’ own list of findings [Khlaut et al. 2026b, D.1 Cross-center transfer] and not with the 18 labels of CT-RATE. They therefore cannot be set beside 0.864, although model, scans, and authors are the same. Within that test, Jolia 2 is ahead of Jolia by 0.03 on CT-RATE and by 0.08 on scans of the chest from another hospital.

**To remember.** A difference of 0.01 between scores of different papers near 0.87 does not decide between encoders. Choose by the test that resembles your use, or run both on your own patients.

### Transfer to another hospital

RAD-ChestCT shows what happens to the scores elsewhere. In the test of ORGANIC-3D, with sentences and without labels of either set, CT-CLIP falls to 0.625, or by 0.11 [Liu et al. 2026b, Table 1], Jolia to 0.666, or by 0.09 [Liu et al. 2026b, Table 1], and COLIPRI to 0.748, or by 0.07 [Liu et al. 2026b, Table 1]. Only the Merlin model does not lose, with 0.607 [Liu et al. 2026b, Table 1]. It had started low, and CT-RATE was a foreign data set for it as well. JECT’s authors found the same pattern in their own test, with losses of 0.05 to 0.11 [Ko et al. 2026, Table S13] and a small gain for the Merlin model. With a probe the Merlin model loses as well: in the test of COLIPRI’s authors it falls from 0.826 to 0.709 [Wald et al. 2025b, Table 1], or by 0.12. Its gain with sentences thus says little about its features.

> **Calculation.** Change of the AUROC from CT-RATE to RAD-ChestCT: CT-CLIP: 0.625 − 0.732 = −0.107; COLIPRI: 0.748 − 0.822 = −0.074; Jolia: 0.666 − 0.753 = −0.087; Merlin model: 0.607 − 0.589 = +0.018

The fall has several causes that cannot be separated with these data. The scanners and the patients differ. So do the labels, which were made by rules in one case and by a language model in the other. Sixteen findings after a translation are not the same as eighteen. A loss of 0.07 to 0.11 therefore does not measure what the *encoder* alone loses, which may be less or more. It is far larger than the uncertainties of §4. The order of the four models stays the same in the test of ORGANIC-3D.

**To remember.** An encoder can lose about 0.1 of its AUROC in another hospital. Test the candidates on scans from the place where they will be used.

Published AUROCs on RAD-ChestCT and on the Merlin data set (December 2026)

Compare only within a row. The Merlin model was trained on data from the hospital of the Merlin data set. So were Jolia [Khlaut et al. 2026a, Appendix C Baseline Comparison, ‘Pretraining-data comparison’], ORGANIC-3D [Liu et al. 2026b, Section 4.1 Datasets], and FlexiCT [Li et al. 2026a, Section 4.1 Pretraining data curation], so for these encoders the test on the Merlin data set is internal. The same holds for VoxelFM, which was trained on the training part of this data set [Moreno-Aguado et al. 2026, Section 4.1 Dataset preparation]. CT-CLIP and COLIPRI were trained on chest CT only.

| Test                                   |                                    CT-CLIP |                               Merlin model |                               COLIPRI |                                 Jolia |                      Own model of the team |
|:---------------------------------------|-------------------------------------------:|-------------------------------------------:|--------------------------------------:|--------------------------------------:|-------------------------------------------:|
| **RAD-ChestCT**                        |                                            |                                            |                                       |                                       |                                            |
| ORGANIC-3D, sentences                  |                                      0.625 |                                      0.607 |                                 0.748 |                                 0.666 |          0.797 [Liu et al. 2026b, Table 1] |
| JECT, sentences                        |                                      0.625 |                                      0.609 |     0.718 [Ko et al. 2026, Table S13] |                                 0.613 |          0.720 [Ko et al. 2026, Table S13] |
| ULTRA, sentences                       |            0.616 [Yu et al. 2026, Table 2] |                                          – |       0.740 [Yu et al. 2026, Table 2] |       0.618 [Yu et al. 2026, Table 2] |            0.798 [Yu et al. 2026, Table 2] |
| COLIPRI, best of several probes        |         0.541 [Wald et al. 2025b, Table 1] |         0.709 [Wald et al. 2025b, Table 1] |    0.762 [Wald et al. 2025b, Table 1] |                                     – |                                  (COLIPRI) |
| NV-Reason-CT, asked about each finding |                                          – |                                          – |                                     – |                                     – |                                      0.796 |
| **Merlin data set**                    |                                            |                                            |                                       |                                       |                                            |
| ORGANIC-3D, sentences, released labels |          0.598 [Liu et al. 2026b, Table 1] |          0.643 [Liu et al. 2026b, Table 1] |     0.708 [Liu et al. 2026b, Table 1] |     0.762 [Liu et al. 2026b, Table 1] |                                      0.901 |
| ORGANIC-3D, sentences, new labels      |                                      0.571 |                                      0.603 |                                 0.655 |                                 0.713 |                                      0.877 |
| Jolia, 8 sentences                     |      0.607 [Khlaut et al. 2026a, Table 14] |      0.777 [Khlaut et al. 2026a, Table 14] | 0.717 [Khlaut et al. 2026a, Table 14] | 0.780 [Khlaut et al. 2026a, Table 14] |                                    (Jolia) |
| FlexiCT, sentences                     |                                          – |         0.825 [Li et al. 2026a, Table S21] |    0.737 [Li et al. 2026a, Table S21] |                                     – |         0.872 [Li et al. 2026a, Table S21] |
| Jolia, linear probe                    |       0.649 [Khlaut et al. 2026a, Table 1] |       0.829 [Khlaut et al. 2026a, Table 1] |  0.753 [Khlaut et al. 2026a, Table 1] |  0.836 [Khlaut et al. 2026a, Table 1] |                                    (Jolia) |
| VoxelFM, attention probe               | 0.538 [Moreno-Aguado et al. 2026, Table 1] | 0.810 [Moreno-Aguado et al. 2026, Table 1] |                                     – |                                     – | 0.797 [Moreno-Aguado et al. 2026, Table 1] |

The result of §2 returns on the abdomen. For the Merlin model on its own data set, tests with sentences give 0.643 (ORGANIC-3D’s authors), 0.777 [Khlaut et al. 2026a, Table 14] (Jolia’s authors), and 0.825 [Li et al. 2026a, Table S21] (FlexiCT’s authors). Within the one team that used both protocols, Jolia’s authors, a linear probe is better than sentences by 0.05, with 0.829.

The labels are part of the test as well. In the test of ORGANIC-3D’s authors, the new labels lower every score in this table by 0.02 to 0.05.

**To remember.** The labels are part of the test. Before you compare two scores on the same scans, make sure that both were calculated with the same labels.

### Questions before a comparison

A difference between two published scores can be attributed to the models only if all of the following questions are answered with yes.

1.  Are the scans the same, in the same version of the test set, and counted in the same way?
2.  Are the findings and the source of the labels the same?
3.  Is the protocol the same, with the same use of labels from the test data set?
4.  For an F1, are the threshold and the average the same?
5.  Were the choices made outside the test set, or at least in the same way for both?
6.  Was each model given its scans as in its training?
7.  Is the difference larger than its uncertainty, counted by patient and paired?

Further published results on CT-RATE (December 2026)

The table lists other results that appear in comparisons, with what must be known to read them. The first part contains systems whose training used labels of CT-RATE. Rows marked with an asterisk were taken from the comparison by NV-Reason-CT’s authors, and we did not read the original paper.

| Model                    |                                                                                           AUROC |                                                                                              F1 | Kind of F1                                        | Conditions                                                                                                                                                   |
|:-------------------------|------------------------------------------------------------------------------------------------:|------------------------------------------------------------------------------------------------:|:--------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|
| NV-Reason-CT             |                                                                                           0.871 |                                                                                           0.614 | macro, from written answers without a threshold   | asked about each finding, 3,002 volumes, AUROC from a separate run without reasoning                                                                         |
| VoxelFM                  |                                                                                           0.870 |    0.581 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’] | macro, 0.5                                        | attention probe, 3,039 volumes                                                                                                                               |
| ULTRA                    |                                                                 0.875 [Yu et al. 2026, Table 2] |                                                                                               – | –                                                 | sentences, trained with sentences for the 18 findings [Yu et al. 2026, Section 4.1 Training and Evaluation Datasets], training step chosen on the test scans |
| Pillar-0\*               |                                                                                           0.861 |    0.544 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’] | macro                                             | probe by a third team                                                                                                                                        |
| Rad-VL-JEPA              |                                                              0.859 [Wang et al. 2026d, Table 1] |                                                              0.583 [Wang et al. 2026d, Table 9] | macro, highest F1 on training data                | trained once (Wang et al. 2026d)                                                                                                                             |
| CT-SSG\*                 |                                                                                           0.836 |    0.572 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’] | macro                                             | trained for this task, from weights for photographs                                                                                                          |
| CT-CLIP, VocabFine       |                                                                                           0.756 |                                                                                           0.738 | weighted, corner                                  | authors’ own test                                                                                                                                            |
| **No labels of CT-RATE** |                                                                                                 |                                                                                                 |                                                   |                                                                                                                                                              |
| FlexiCT                  | 0.813 [Li et al. 2026a, Section 2.5 Clinical language enables zero-shot disease classification] | 0.509 [Li et al. 2026a, Section 2.5 Clinical language enables zero-shot disease classification] | positive, average stated in two ways (§3), corner | sentences, authors’ own test (Li et al. 2026a)                                                                                                               |
| COLIPRI                  |                                                                                           0.816 |                                                                                           0.472 | macro, 0.5                                        | sentences, test of NV-Reason-CT                                                                                                                              |
| fVLM                     |                                                               0.778 [Shui et al. 2025, Table 2] |                                                               0.751 [Shui et al. 2025, Table 2] | weighted                                          | sentences, 16 findings, authors’ own test, trained with summarised reports [Zhao et al. 2025a, Table 2] (Shui et al. 2025)                                   |
| HLIP, original reports   |                                                              0.777 [Zhao et al. 2025a, Table 2] |                                                              0.747 [Zhao et al. 2025a, Table 2] | weighted                                          | sentences, authors’ own test (Zhao et al. 2025a)                                                                                                             |
| HLIP, summarised reports |                                                              0.787 [Zhao et al. 2025a, Table 2] |                                                              0.755 [Zhao et al. 2025a, Table 2] | weighted                                          | the same                                                                                                                                                     |

By the column of F1 alone, HLIP with 0.755 would be the best model of all, ahead of NV-Reason-CT with 0.614. Its AUROC is lower by 0.08. §3 explains the contradiction: the two numbers are different averages.

**To remember.** Sort such a table by the kind of F1 before you sort it by value.

**To remember.** Published scores support statements within one test. Across tests, trust only an order that returns when other teams repeat the comparison.

## 7. Encoder scores as forecasts

**In short.** An encoder is usually chosen as a part of a system that writes reports. To train a language model for every candidate costs hours for each. CheapCT asks whether a probe that is trained in less than a minute puts the encoders in the same order. In this study it nearly did, with a rank correlation of 0.90. The evidence consists of nine variants of six encoders on one data set. The same study shows that a report with the wrong patient’s scan still scores 0.28, so a score means little without this value beside it.

The previous sections judged encoders by their own scores. In this series, the encoder is a means: it feeds a language model that writes the report (see Lecture 2.1). It is not obvious that the better features lead to the better report. The language model might not use them, or it might need something that a probe does not test.

### Probe and report

The authors of CheapCT measured both (Liang et al. 2026b). They took six encoders and formed nine variants [Liang et al. 2026b, Section 4.2 The testbed], because for three of them they reduced the many tokens to 216 in two ways [Liang et al. 2026b, C.1 Encoders and representations], with their own method ORCA, which groups the tokens by organ (see Lecture 2.1), or with averages over a regular grid. For each variant they did two things.

- **The inexpensive test.** They trained a probe on the features and measured its AUROC for the 18 findings of CT-RATE.
- **The expensive test.** They connected the features with the language model Llama-3.1-8B, trained it to write reports, and measured the macro F1 of the 18 labels read from these reports (CE-F1, §3).

Figure 5 shows the nine results. The variant with the lowest AUROC, 0.72, has the lowest F1, 0.31. Those with 0.84 and 0.85 have the highest, 0.47 to 0.49. The rank correlation, which is 1 when both tests produce the same order, is 0.90 [Liang et al. 2026b, Section 5.1 Forecast agreement]. With three other language models it was between 0.83 and 0.93 [Liang et al. 2026b, Section 5.2 Across backbones].

**Figure 5.** Nine variants of six encoders on CT-RATE. The better the probe, the better the reports of a language model trained on the features. The dashed lines show the F1 that remains when the scan is replaced. *Try:* select a variant to read its values, or change to the score of whole reports, GREEN. *Simplified:* the points use the rounded values of the publication, and the lines are means over all variants.

The saving is large. On one GPU the probe took 14 seconds for one variant and 49 for another, and the training and evaluation of the report generator 10.7 and 14.9 hours [Liang et al. 2026b, Section 5.7 Cost], about 2,800 and 1,100 times as long.

> **Calculation.** Training of a report generator against a probe: 10.7 hours × 3,600 ÷ 14 seconds = 2,751; 14.9 hours × 3,600 ÷ 49 seconds = 1,095

**To remember.** If an inexpensive test is to replace an expensive one, let both judge the same candidates and compare the two orders. The rank correlation measures how far they agree as a whole. It can be high although the order of the best is wrong, so compare the best candidates separately.

### Limits of the forecast

Nine points are few, and they are not nine independent encoders. Three encoders appear twice. As an illustration, a rank correlation of 0.90 with nine independent points would have a 95% interval from about 0.48 to 0.98. The authors themselves speak of a wide interval [Liang et al. 2026b, Section 5.1 Forecast agreement]. In their study the forecast was nevertheless useful: the encoder that the probe ranked first reached 95 to 100% of the best score in the expensive tests [Liang et al. 2026b, Section 5.1 Forecast agreement]. The figure also shows where the forecast fails to help. Among the four best variants the probe differs by 0.01, and it cannot say which is best.

> **Calculation.** 95% interval of a rank correlation of 0.90 with nine points: Fisher’s transformation, standard error for ranks after Bonett and Wright: √((1 + 0.90² ÷ 2) ÷ (9 − 3)) = 0.48; 0.48 to 0.98

The conditions of the study limit it as well. Both tests used the same data set and the same 18 findings, so agreement is easier than it would be with another hospital or another task. The F1 of the reports was read at the training step with the best result on the test data [Liang et al. 2026b, C.2 Implementation details], and the probe in the same way [Liang et al. 2026b, C.3 Probe readout and training], which §5 warns against. Each language model was trained once. On the Merlin data set, four variants were too few for a correlation [Liang et al. 2026b, Section 5.6 Generality to Merlin Dataset]. With one language model, the forecast of GREEN, a score for the content of whole reports, fell to 0.50 [Liang et al. 2026b, Section 5.2 Across backbones]. The authors call their method a forecast and no replacement for the training [Liang et al. 2026b, Section 6 Discussion].

**To remember.** On the evidence of this one study, use a probe to exclude clearly weak encoders, and train the language model for the best few. The probe could not choose among these.

### The score with an exchanged scan

An F1 of 0.42, the mean of the nine variants, sounds moderate. To see what the image contributes, the authors gave the trained language models something else instead of the scan, and scored their reports again.

- **Noise.** Random numbers with the same mean and variance as the real features. The F1 fell to 0.20 [Liang et al. 2026b, Section 5.5 The floor control].
- **An exchanged scan.** The features of another patient. The F1 fell to 0.28.

A language model that sees the wrong patient still writes a plausible report. It mentions the common findings, and by chance some of them are right. Two thirds of the mean score can thus be reached without the patient. The right scan adds 0.14.

> **Calculation.** The F1 with the right scan above the two floors: 0.42 − 0.20 = 0.22 above noise; 0.42 − 0.28 = 0.14 above an exchanged scan

The distance to this *floor* has to be read beside the score. It does not divide the correct findings into guessed and seen ones. Even a system that finds everything would score about 0.19 with exchanged scans, the mean share of the findings, because patients share findings. For the weakest variant, with 0.31, the floor was equally high [Liang et al. 2026b, Table 9]: by this measure, the right scan gave no better reports than a wrong one. For the three best, the distance was about 0.2 [Liang et al. 2026b, Table 9]. Scores that count common words did not notice the exchange. They stayed almost as high as with the right scan [Liang et al. 2026b, Section 5.5 The floor control]. GREEN, which is meant to judge the clinical content of whole reports, hardly noticed it either. Its mean over the nine variants is 0.31 with the right scan and 0.29 with an exchanged one [Liang et al. 2026b, Table 2], and the authors also describe this gain as small [Liang et al. 2026b, D.2 Floor control per encoder]. With noise it falls to 0.12 [Liang et al. 2026b, Table 2], and the authors count GREEN, like the F1, among the scores that fall without the right scan [Liang et al. 2026b, Section 5.5 The floor control].

> **Calculation.** Means of the nine variants, whole reports: F1: 0.42; GREEN: (0.25 + 0.30 + 0.30 + 0.31 + 0.32 + 0.31 + 0.32 + 0.33 + 0.35) ÷ 9 = 0.31

**The constructed scan, exchanged.** Suppose that the language model receives the features of another patient instead of the constructed scan. It may still write “pulmonary nodule”, because 45% of the scans in CT-RATE have this label, and be credited with a correct finding. It will hardly write “small pericardial effusion”, which occurs in 7%. Rare findings show whether a system looks at the patient.

This test needs no further training, only a second set of reports. It should accompany every score for generated reports.

A related test used 2,270 questions about places in 405 chest CT volumes [Kilicarslan 2026, Abstract]. Claude Opus 5.5, a general model by Anthropic, scored 60.9% without the images, and CT-CHAT, a published model for chest CT, 49.7% with them [Kilicarslan 2026, Abstract]. These are two different models, and the images helped both. Access to the scans through a viewer raised the result of Opus by 7.4 points [Kilicarslan 2026, Abstract] and the images raised that of CT-CHAT, in a run by the same author, by 2.7 [Kilicarslan 2026, Abstract]. The answers were judged by three language models, two of them Claude models [Kilicarslan 2026, Section 2 Methods, ‘Jury’]. Lecture 4.4 examines the test.

**To remember.** Score every report generator a second time with the scans exchanged between patients. A clear difference is evidence that it uses the scan. To choose between two systems, look at the score as well, because the floor also depends on how often a system reports a finding. A good probe does not replace this test, because it shows what the features contain and not what the finished system uses.

## 8. Summary

- **Labels come from reports.** On CT-RATE, RAD-ChestCT, and the Merlin data set, a program read the correct answers from the text. A score measures agreement with the report, and says nothing about the side, the size, or the place of a finding (§1).
- **A score belongs to encoder and protocol.** Comparisons with sentences test whether image and text match, and probes test what the features contain. The wording of a sentence alone moved the AUROC of one encoder by 0.16 (§2).
- **F1 depends on threshold, average, and prevalence.** The first two alone move the mean F1 of an unchanged classifier with an AUROC of 0.73 from 0.20 to 0.78. A program that always says “no” reaches a weighted F1 of 0.73 on CT-RATE (§3).
- **The patient is the unit.** The mean AUROC on CT-RATE is known to about 0.005 to 0.01 if the errors of the findings are independent, and that of a rare finding to 0.03 to 0.05. The difference between two models is usually known more exactly if both are tested on the same patients (§4).
- **Selection raises scores.** Sentences, thresholds, and settings that were chosen on the test set make a result too high. For one choice of sentences or thresholds, we estimate less than 0.01 under simple assumptions. Repeated choices by many groups on the same test set are not covered (§5).
- **Only results within one test can be compared.** The order of CT-CLIP and the Merlin model reverses between sentences and probes, and the size of this reversal depends on the sentences. COLIPRI’s lead over both returns in every test on CT-RATE (§6).
- **A probe is a useful forecast.** In one study with nine variants, it ordered encoders almost as the training of a report generator did. A report about the wrong patient still reached an F1 of 0.28 (§7).

**To remember.** When you read a table of encoders, examine the scans, the labels, the protocol, the kind of F1, and the choices on the test set. Compare the models only if these agree, and count the uncertainty by patient.

## 9. Open questions

**How good are the labels?** In the held sources we found no comparison of the 18 labels of CT-RATE with an independent reading of the images. Without one, nobody knows which AUROC a perfect reader would reach. A sample of a few hundred scans, read by several radiologists, would answer this, and it would also show for which findings a higher score is still possible.

**For whom do the encoders work less well?** A mean can hide a group of patients in which a model fails. In other medical image tasks, differences of up to 20% on important subgroups [Oakden-Rayner et al. 2019, Section 1 Introduction] were hidden in this way. For the 18 findings of CT-RATE we found, in the held sources, no scores by scanner, sex, or age of the patient, or by size of the finding. One larger study shows that such a report is possible. The authors of FORA, a model for CT of the whole body, tested it on scans of their own hospitals and found an AUROC between 0.873 and 0.925 across age groups [Er et al. 2026, Section 2.2 Recognition performance exceeds existing CT models in every examination type], and smaller differences between the sexes and between makers of scanners [Er et al. 2026, Section 2.2 Recognition performance exceeds existing CT models in every examination type].

**How many patients does a test need?** The interval of §4 can be turned around. It then gives the number of patients that a test needs to show a difference of a chosen size. No paper on these encoders that we hold plans its test in this way, and none states which difference for a single rare finding CT-RATE could show.

**Are the place and the size right?** A label says that a nodule is present. A test that also asks for its lobe or its diameter would separate models that see the nodule from models that know how common nodules are. Lecture 4.4 discusses such tests for reports.

**Are the probabilities usable?** A radiologist who sees “80%” expects to be right in four cases of five. This property is called calibration. Among the encoders of §6, we found it reported only for FORA. Its authors give a calibration error of 0.0003 in the median over the findings [Er et al. 2026, Section 2.2 Recognition performance exceeds existing CT models in every examination type]. Most of their findings are rare, however, and for a rare finding such an error is small almost by itself. Lecture 3.3 returns to calibration. It matters as soon as a score is shown to a person or decides about the order of a work list.

**Which test predicts use?** All scores in this lecture were obtained afterwards, with stored scans. Studies with radiologists have begun. In a randomised trial with 12 radiologists, help from the model CARE raised the diagnostic accuracy from 78.3% to 91.5% [Zhuang et al. 2026, Abstract]. The developers of CARE ran the trial themselves, at one hospital, with 310 cases [Zhuang et al. 2026, Section 3 Discussion] of head, chest, and abdomen [Zhuang et al. 2026, Cohort composition and study design]. Each radiologist read the same cases with and without the model, four weeks apart [Zhuang et al. 2026, Cohort composition and study design]. The trial thus measured how well they read, and not the effect on patients. Lecture 5.2 describes it. Whether an encoder with an AUROC of 0.87 helps more in a department than one with 0.83 has not been examined in any work we hold.

**To remember.** The largest gaps are in the tests and not in the models. Labels from the image, results by subgroup, and calibration would each add more than another decimal of the mean AUROC.

## 10. Check yourself

**Explain**

1.  Why does the precision of a classifier fall when a finding becomes rarer, although sensitivity and specificity stay the same?
2.  Why can a zero-shot score be low although the features of an encoder contain the finding?

**Estimate**

3.  A finding is present in 10% of 1,000 scans. A classifier has a sensitivity and a specificity of 80%. Calculate the precision, the positive F1, and the weighted F1.
4.  What does a program achieve on this test that always says “no”?
5.  A rare finding is present in 223 of 3,002 volumes. The volumes come from 1,304 patients. An interval of ±0.030 for the AUROC was calculated by volume. Estimate the interval by patient.

**Diagnose**

6.  Paper A reports an F1 of 0.75 on CT-RATE, and paper B an F1 of 0.51. B claims, nevertheless, that its model is better, and shows a higher AUROC. How can both be right?
7.  A colleague fine-tunes an encoder on CT-RATE. In the internal test, 10% of the training volumes, the AUROC is 0.95, and on the official test set 0.84. What do you examine first?

**Decide**

8.  Two encoders reach 0.861 and 0.868 on the same 3,002 volumes. The authors conclude that the second is better. Which calculation do you request?
9.  You want to choose one of eight encoders for a report generator and can afford to train two language models. How do you proceed?
10. An encoder has a low zero-shot score. Its authors say that the wording of the sentences is to blame, and not the features. Which tests separate the two explanations?

Answers

1.  Precision compares the correct alarms with the false ones. With fewer scans that have the finding, the correct alarms decrease, and with more that do not, the false alarms increase. Sensitivity and specificity are each calculated within one of the two groups, so the sizes of the groups do not enter (Background).
2.  The score also depends on the text encoder and on the wording of the sentence. If the sentence does not resemble the reports of the training, its vector lies in the wrong place. A probe would show whether the information is present (§2).
3.  There are 100 scans with the finding, of which 80 are found and 20 missed, and 900 without it, of which 180 cause false alarms. The precision is 80/260 = 0.31, and the positive F1 is 160/(160 + 180 + 20) = 0.44. The negative F1 is 1,440/(1,440 + 200) = 0.88, and the weighted F1 is 0.1 × 0.444 + 0.9 × 0.878 = 0.83 (§3).
4.  Its positive F1 is 0. Its negative F1 is 1,800/1,900 = 0.95, and its weighted F1 is 0.9 × 0.947 = 0.85. It thus exceeds the classifier of question 3 on the weighted F1 (§3).
5.  The number of independent cases falls from 3,002 to 1,304, by a factor of 2.3. The interval widens by about the square root of this factor, 1.5, to about ±0.046. This is the cautious case, in which further volumes of a patient add nothing (§4).
6.  A may report the weighted F1 and B the macro F1 of the positive answers. For a classifier with an AUROC of 0.73, the first is about 0.7 to 0.8 and the second 0.2 to 0.4. Thresholds may differ as well. The AUROC does not depend on either choice, but the scans and the protocol still have to agree (§3).
7.  Whether the internal test was divided by patient. If it was divided by volume, reconstructions of the same examination lie on both sides. If it was divided by patient, ask whether the encoder had already been pretrained on these training scans and their reports. A setting that was chosen on the internal test probably explains only a small part (§5).
8.  The interval of the *difference*, by a bootstrap that draws patients and uses the same patients for both encoders. The interval of each score, about ±0.005 to ±0.008, cannot decide it. In addition, ask whether the settings were chosen on these scans, and whether a second training gives the same order (§4, §5).
9.  Test all eight with one probe, one procedure, and each encoder’s own preprocessing, and choose the settings on training patients. Train the language model for the best two. Then score the reports also with exchanged scans, and prefer the encoder with the higher score, provided that it lies clearly above this floor (§7).
10. A linear probe on the same scans shows whether the features contain the findings. A second zero-shot test with several other sentences, or with mean vectors of real reports, shows whether the wording limits the score. If other sentences raise the score, the wording is a likely cause. If they do not, look at the probe. It has learned from labels, so compare it with the probes of other encoders and not with the zero-shot score. If it is good, the features contain the findings, and the match between image and text fails. If it is low as well, the features are the likely cause, provided that the encoder received its scans as in its training (§2).

## 11. Limits of the evidence

The conclusions of this lecture rest on different kinds of evidence, which should not be confused.

- **Calculated.** The effect of threshold, average, and prevalence on F1 follows from the definitions. Its size was calculated for constructed scores with normal distributions. Published values agree with it, but the shape of the scores of real encoders is not published.
- **Measured several times.** The influence of the protocol is supported by ten tests of eight teams. Each of these teams tested others beside a model of its own, and the sentences for the models were chosen in different ways.
- **Measured once.** The forecast of CheapCT and the scores with exchanged scans come from one study on one data set, with one training for each language model.
- **Not measured.** The agreement of the labels with the images of CT-RATE, and the use of these encoders in a clinic.

All tests on CT-RATE use the same 1,304 patients of one hospital. Many of the papers are preprints from 2026 that have not been reviewed.

Table of evidence

| Result                                                    | Source                                                                                                | Kind of evidence                                  | Cases and validation                                           |
|:----------------------------------------------------------|:------------------------------------------------------------------------------------------------------|:--------------------------------------------------|:---------------------------------------------------------------|
| Same weights, AUROC 0.574 to 0.770                        | eight teams (§6) and three further papers (Figure 1)                                                  | our collection of published values                | CT-RATE test set, 1,544 to 3,039 volumes, internal for CT-CLIP |
| Wording of the sentence: 0.16                             | COLIPRI’s authors, own model                                                                          | one comparison of eight wordings                  | 1,197 volumes from the training part of CT-RATE                |
| F1 from 0.20 to 0.78                                      | our calculation                                                                                       | constructed scores, real shares of positive scans | 18 findings of CT-RATE                                         |
| Macro F1 0.531 and weighted F1 0.738 for the same answers | NV-Reason-CT’s authors, own model                                                                     | measured                                          | RAD-ChestCT, 3,630 volumes, external                           |
| Paired interval +0.001 to +0.005                          | LightAlign’s authors, own method                                                                      | bootstrap over patients                           | CT-RATE test set, 3,002 volumes                                |
| Loss of 0.07 to 0.11 in another hospital                  | ORGANIC-3D’s authors, others’ models                                                                  | zero-shot, each model once                        | CT-RATE 3,002 and RAD-ChestCT 3,630 volumes                    |
| Rank correlation 0.90 of probe and report                 | CheapCT’s authors, mostly others’ encoders, with a combination and a reduction of tokens of their own | nine variants, one training each                  | CT-RATE, internal                                              |
| F1 of 0.28 with an exchanged scan                         | CheapCT’s authors                                                                                     | mean of the nine variants                         | CT-RATE, internal                                              |

**To remember.** Separate what was calculated from what was measured, and look at the last column. Most measured results here come from one data set, which is internal for some of the models.

**To remember.** The lecture shows well how a score can mislead, and only roughly which encoder is best.

## Further reading

- Lipton et al. (2014): which thresholds maximise F1, and why the measure favours common findings (Lipton et al. 2014).
- Bouthillier et al. (2021): sources of chance in comparisons of learning methods (Bouthillier et al. 2021).
- Kapoor and Narayanan (2022): kinds of leakage, with examples from many sciences (Kapoor and Narayanan 2022).
- Oakden-Rayner et al. (2020): groups of patients that a mean score hides (Oakden-Rayner et al. 2019).
- Myronenko et al. (2026): the most careful published comparison of protocols on CT-RATE, in the section on NV-Reason-CT’s evaluation (Myronenko et al. 2026).
- Liang et al. (2026): the study behind CheapCT (Liang et al. 2026b).

## References

- Blankemeier et al. 2024. Merlin: A Computed Tomography Vision-Language Foundation Model and Dataset. https://arxiv.org/abs/2406.06512
- Bouthillier et al. 2021. Accounting for Variance in Machine Learning Benchmarks. https://arxiv.org/abs/2103.03098
- Draelos et al. 2020. Machine-Learning-Based Multiple Abnormality Prediction with Large-Scale Chest Computed Tomography Volumes. https://arxiv.org/abs/2002.04752
- Er et al. 2026. Reliable and grounded reporting of any computed tomography scan with FORA. https://arxiv.org/abs/2611.32823
- Hamamci et al. 2024b. Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography. https://arxiv.org/abs/2403.17834
- Kapoor and Narayanan 2022. Leakage and the Reproducibility Crisis in ML-based Science. https://arxiv.org/abs/2207.07048
- Khlaut et al. 2026a. Jolia: Concept-Level Vision-Language Alignment for 3D CT Contrastive Learning. https://arxiv.org/abs/2606.24570
- Khlaut et al. 2026b. Jolia 2: Reconciling Vision-Language Alignment and Dense Visual Learning for 3D CT Foundation Models. https://arxiv.org/abs/2611.38128
- Kilicarslan 2026. The Value of the CT in the Scores: A Text-Only Baseline and a Multimodal LLM CT Reader on CT-SpatialVQA. https://arxiv.org/abs/2612.03972
- Ko et al. 2026. JECT: Addressing the Context Shortcut in Joint-Embedding Predictive Learning for Chest CT. https://arxiv.org/abs/2611.31849
- Kumar et al. 2022. Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution. https://arxiv.org/abs/2202.10054
- Li et al. 2026a. Universal CT Representations from Anatomy to Disease Phenotype through Agglomerative Pretraining. https://arxiv.org/abs/2605.21906
- Li et al. 2026b. Positive, Negative, or Unmentioned: Constrained 3D CT Report Generation via Masked Diffusion. https://arxiv.org/abs/2611.38834
- Liang et al. 2026b. When Do Cheap Probes Predict Expensive Training? Probing 3D-CT Encoders for Text Generation. https://arxiv.org/abs/2607.22771
- Lipton et al. 2014. Thresholding Classifiers to Maximize F1 Score. https://arxiv.org/abs/1402.1892
- Liu et al. 2026b. ORGANIC3D: Grounding 3D CT Vision Language Models in Organ Level Image Text Coupling. https://arxiv.org/abs/2611.23529
- Moreno-Aguado et al. 2026. Learning Robust Visual Features in Computed Tomography Enables Efficient Transfer Learning for Clinical Tasks. https://arxiv.org/abs/2604.04133
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Nodule diagnostic algorithms in screening (PMC7947388). Pulmonary nodule radiological diagnostic algorithm in lung cancer screening. https://pmc.ncbi.nlm.nih.gov/articles/PMC7947388/
- Oakden-Rayner et al. 2019. Hidden Stratification Causes Clinically Meaningful Failures in Machine Learning for Medical Imaging. https://arxiv.org/abs/1909.12475
- Saito and Rehmsmeier 2015. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. https://pmc.ncbi.nlm.nih.gov/articles/PMC4349800/
- Shui et al. 2025. Large-scale and Fine-grained Vision-language Pre-training for Enhanced CT Image Understanding. https://arxiv.org/abs/2501.14548
- Sun et al. 2026. What Matters for Cross-Modal Alignment. https://arxiv.org/abs/2611.20000
- Wald et al. 2025b. Comprehensive language-image pre-training for 3D medical image understanding. https://arxiv.org/abs/2510.15042
- Wang et al. 2026d. Decoupling Perception from Generation for Agentic 3D CT Report Generation. https://arxiv.org/abs/2611.29167
- Yu et al. 2026. ULTRA: A Unified Lifted Transformer for 3D CT Vision-Language Pretraining with 2D X-rays. https://arxiv.org/abs/2612.00288
- Zhao et al. 2025a. Towards Scalable Language-Image Pre-training for 3D Medical Imaging. https://arxiv.org/abs/2505.21862
- Zhuang et al. 2026. A generalizable vision-language CT foundation model for real-world clinical utility. https://arxiv.org/abs/2612.02207
