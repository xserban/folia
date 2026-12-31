# Pretraining of 3D CT Encoders

Source: https://xserban.github.io/folia/ct-vlm/posts/p1-2-pretraining/ · Version 0.29 (2026-12-28) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Wald et al. 2025b, Section 3.1 Report preprocessing], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what the training of an encoder for chest CT rewards, and what it leaves unrewarded. The lecture builds on Lecture 1.1 and assumes that the reader knows transformers, the softmax, and the cross-entropy.*

## Introduction

A model that reports on a chest CT consists of an encoder, which turns the scan into vectors, and a language model, which turns the vectors into text. Lecture 1.1 followed a scan to the point at which it enters the encoder as 13,824 tokens. This lecture treats the training of the encoder before a language model is attached to it. This stage is called *pretraining*.

Pretraining needs an objective, a task whose error can be calculated for millions of scans without a person marking each one. Four kinds are in use. The encoder can learn to match a scan with its report, to restore parts of a scan that were hidden, to give the same answer for different views of one scan, or to outline organs that a program has marked. The choice decides which differences between scans the encoder represents. A difference that never changes the error need not be represented, and the language model cannot recover it afterwards.

This lecture addresses three questions. What does each objective reward, and what does it leave unrewarded? Why does matching with reports fail in a particular way when many patients are normal? And what is known about the choice between the objectives, as far as the data and the computation were held equal?

The lecture builds on Lecture 1.1 and uses its scan, its grid, and its description of the data set CT-RATE. It assumes that the reader knows transformers, the softmax, and the cross-entropy.

**Running example.** The constructed scan of the series has four findings: a nodule of 6 mm in the lower part of the right lung, a small amount of fluid beside the left lung, calcium in an artery of the heart, and a small amount of fluid around the heart. Here it becomes the first member of a small training batch. *The batch is constructed as well.* It has eight pairs of a scan and a report, and three of the eight reports state that the examination is normal. These three reports are the subject of the main calculation.

**Outline.** The background section describes the reports and the ways in which an encoder is tested. §1 explains the alignment of scans with reports. §2 contains the main calculation, which shows that equal reports set a lower limit on the loss, and discusses what follows for large batches. §3 turns to alignment organ by organ. §4 and §5 treat the objectives that need no report. §6 compares the objectives, states for each study what was held equal, and discusses how they are combined.

**To remember.** For every pretrained encoder, find out first what its training error depended on. Do not count on a finding that had no influence on the error, and test whether the encoder represents it.

## Background

**In short.** Much of a report is negative or normal, many sentences return unchanged, and a finding that is not mentioned is not always absent. An encoder produces one vector for every token and usually one for the whole scan. Three kinds of test occur in this lecture: classification of findings, retrieval of the report, and segmentation. An objective may train one of the two outputs well and the other badly, so it matters which of them a test uses.

### What a radiology report contains

A report on a CT scan has two main parts. The *findings* section goes through the organs and describes what is seen in each. The *impression* section states the conclusion in a few sentences. The findings section is long. In CT-RATE it has 243 tokens on average, counted with the tokeniser of CXR-BERT [Wald et al. 2025b, Section 3.1 Report preprocessing].

Three properties of this text matter for training. First, much of it is negative or normal, such as “No pleural effusion”. Secondly, the same sentences return again and again. In CT-RATE, 59% of the sentences in the validation reports occur unchanged in 50 or more reports of the training set [Durugöl et al. 2026, Section 1 Introduction]. Thirdly, the text is incomplete. An abnormality that is absent is often not mentioned [Wald et al. 2025b, Section 3.1 Report preprocessing], so silence can mean “absent”, “not looked for”, or “overlooked”.

The English reports of CT-RATE are, moreover, translations from Turkish, made by a program and corrected by medical students [Hamamci et al. 2024b, Creating the CT-RATE dataset]. An encoder trained on them learns the style of one hospital and of one translation program along with the findings.

**To remember.** When a report serves as the label of a scan, decide how a finding that it does not mention is counted. Silence can mean that the finding was absent, that nobody looked for it, or that it was overlooked.

### What the encoder produces and how it is tested

An encoder produces one vector for every token of the scan. We call these the patch features. For matching with a report, they are usually combined into one vector for the whole scan, either by averaging or by an additional token, written \[CLS\], that collects information from all the others.

A language model for reports normally reads the patch features, whereas a search for similar scans needs the single vector. An objective may train one of the two well and the other badly, so it matters which of them a test uses.

Three kinds of test occur in this lecture. Lecture 1.3 discusses them in detail, with their weaknesses.

- **Classification of findings.** In a linear probe, the encoder stays fixed and a linear classifier for each finding is trained on its output. In a zero-shot test, no classifier is trained. The scan is compared with two sentences such as “Consolidation is present” and “Consolidation is not present”, and the difference between the two similarities is the score of the finding. (A consolidation is a part of the lung whose air spaces are filled with fluid or cells.) Both tests are scored by the AUROC, where 0.5 is chance and 1 is perfect (see the box in the background section of Lecture 1.1).
- **Retrieval.** The model has to find the report of a scan among all reports of the test set. Recall at 5, or R@5, is the share of scans whose own report is among the five best matches.
- **Segmentation.** The outline of an organ or a lesion is predicted from the patch features. The *Dice* score is twice the overlap of the predicted and the true region divided by the sum of their sizes, so 0 means no overlap and 1 a perfect outline. Papers often give AUROC, F1, recall, and Dice in per cent. We write all four from 0 to 1.

The first two tests ask whether the encoder knows that something is present. The third asks whether it knows where. The difference returns in every section.

**To remember.** Before you compare two encoders, check which output was tested, the single vector or the patch features. A report generator reads the patch features, and most published scores for findings describe the single vector.

## 1. Alignment with reports

**In short.** In alignment with reports, the encoder learns to pick the right report for each scan out of a small batch. Whatever helps to tell the reports of a batch apart can be learned, and nothing else is required. One conspicuous finding can be enough, so a small nodule beside it teaches the encoder little. Scans are so large that few fit into a batch, which has shaped the technical solutions. The text encoder matters as well, because it decides which reports count as similar.

### The loss as a choice among reports

A batch contains $B$ scans with their $B$ reports. An image encoder turns scan $i$ into a vector, and a text encoder turns report $j$ into another. Both are scaled to length one, and their product $s_{ij}$ is the similarity of the pair. The contrastive loss treats the training as a choice: for each scan, which of the $B$ reports belongs to it? For scan $i$ it is

$$
\ell_i = -\log \frac{\exp(s_{ii}/\tau)}{\sum_{j=1}^{B} \exp(s_{ij}/\tau)} .
$$

The fraction is the probability that the model gives to the scan’s own report. The number $\tau$ is the temperature. The same loss is calculated for each report over the $B$ scans, and the batch loss is the mean over all scans and reports. This symmetric cross-entropy [Radford et al. 2021, Section 2.3 Selecting an Efficient Pre-Training Method] is the objective of CLIP. It had been used before for medical images and their texts [Zhang et al. 2020, Abstract], and CT-CLIP applied it to chest CT: it raises the similarity of paired volumes and reports and lowers it for all others [Hamamci et al. 2024b, CT-CLIP: Developing a visual-language foundation model with CT-RATE].

**The constructed batch.** The eight pairs are listed below. We chose the similarities to represent an encoder in the middle of its training. It has learned the findings, so scans with similar reports are similar to each other’s reports, and it has learned a little about each individual pair.

| Pair | Report states                             |
|:-----|:------------------------------------------|
| 1    | the four findings of the constructed scan |
| 2    | normal                                    |
| 3    | fluid beside both lungs, enlarged heart   |
| 4    | normal                                    |
| 5    | emphysema (destroyed lung tissue)         |
| 6    | enlarged heart                            |
| 7    | normal                                    |
| 8    | nodule in the left upper lobe, emphysema  |

**Scan 2 chooses its report.** Scan 2 is normal. Its similarity is 0.659 to its own report, 0.553 to report 4, 0.582 to report 7, and at most 0.105 to the other five. With a temperature of 0.07, its own report receives a probability of 0.64, and the loss of the row is 0.44 . Reports 4 and 7 receive 0.14 and 0.21. They state the same as report 2, and §2 examines what this means.

> **Calculation.** The row of scan 2: Differences to its own similarity: 0.106 (report 4), 0.077 (report 7), at least 0.554 (others); exp(−0.106/0.07) = 0.220 and exp(−0.077/0.07) = 0.333. The other five add 0.001; Own report: 1 ÷ (1 + 0.220 + 0.333 + 0.001) = 0.643. Loss: −ln 0.643 = 0.44

Figure 1 shows the probabilities of all eight scans.

**Figure 1.** The constructed batch. Each row is a scan, each column a report, and each cell shows the probability that the scan gives to the report. The outlined cells are the targets. The three normal scans divide their probability among the three normal reports. *Try:* lower the temperature and watch the three normal rows, then switch to targets that are shared among reports that agree in their findings (§2). *Simplified:* the similarities are chosen by us and stay fixed, while a real encoder would change with the loss.

The temperature decides how strongly the loss concentrates on the most similar wrong reports. The gradient with respect to a wrong pair is its probability divided by the temperature. At 0.07, the nearly correct reports carry almost all of the probability, and those that are clearly different contribute nothing. At a temperature of 1, all eight reports receive between 0.10 and 0.18 from scan 2, and the batch loss of 1.67 is not far below that of guessing, ln 8 = 2.08. The loss therefore penalises mainly the hardest wrong matches, and the temperature sets how much [Wang and Liu 2020, Abstract]. CLIP learned the temperature, starting from 0.07 [Radford et al. 2021, Section 2.5 Training].

This behaviour is useful where the hardest wrong matches are truly wrong. In a batch of chest reports, the most similar wrong report is often one that also describes the scan correctly.

**To remember.** Compare a contrastive loss with the value of guessing, the logarithm of the batch size, before you judge it. At a low temperature the loss acts mainly on the most similar wrong reports, so read some of these and see whether they are wrong at all.

### What the loss does not require

The loss asks only for the right choice within the batch. If two pairs differ in several features, a single one is enough to tell them apart [Wald et al. 2025b, Appendix 0.B Extended methods and ablations, ‘0.B.2 Including text generation’].

**The constructed scan in its batch.** Report 1 is the only one that mentions calcium in an artery or fluid around the heart. An encoder that detects one of these two findings identifies report 1 among the eight. Its loss for this pair is then nearly zero, whether or not the encoder represents the nodule of 6 mm. The nodule would help only against a report that agrees in everything else, and a batch of eight contains no such report.

Larger batches make such near matches more frequent, which is one reason to want them. A second limit lies in the text. If the report omits a finding, or states it without a size or a place, the loss does not ask for this information. The authors of Jolia 2 describe the same limit [Khlaut et al. 2026b, Section 1 Introduction]: the text says little, and the scan is compressed into one vector before it meets the text.

What alignment does teach is the vocabulary of findings, and this without a person marking any scan. In the original study, CT-CLIP reached an AUROC 0.102 higher than a supervised classifier [Hamamci et al. 2024b, Surpassing supervised levels with CT-CLIP’s zero-shot multi-abnormality detection] without training on labels. The classifier, CT-Net, had been retrained by the same authors on labels taken from the same reports [Hamamci et al. 2024b, Surpassing supervised levels with CT-CLIP’s zero-shot multi-abnormality detection], so the result compares two ways of using the reports, not reports with expert labels.

**To remember.** Read a sample of the reports before the training and note what they leave out. A size or a place that the text does not state is never asked for, however many scans are added.

### Small batches

CLIP compares each image with 32,768 texts [Radford et al. 2021, Section 2.5 Training] at a time. A CT volume with thousands of tokens needs so much memory that several 3D models were trained with batches of fewer than 50. The table shows how later ones enlarged them.

| Model                                            | Batch                                                                                                           | How it was made possible                                   |
|:-------------------------------------------------|:----------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------|
| Merlin model (abdomen) (Blankemeier et al. 2024) | 18 [Blankemeier et al. 2024, Section 4.2 Vision-Language-EHR Model]                                             | one graphics card, values recalculated instead of stored   |
| COLIPRI (Wald et al. 2025b)                      | 8 or 16 [Wald et al. 2025b, Appendix 0.B Extended methods and ablations, ‘0.B.1 Adapting CLIP to 3D radiology’] | small batch accepted                                       |
| HLIP on CT-RATE (Zhao et al. 2025a)              | 512 [Zhao et al. 2025a, Section 4.3 Chest CT]                                                                   | attention mostly within slices and small groups of slices  |
| Pillar-0 (Agrawal et al. 2025b)                  | up to 256 [Agrawal et al. 2025b, A.0 Pillar-0, ‘Pretraining pipeline’]                                          | vectors collected over eight small batches                 |
| ECT-CLIP (ECT-CLIP (EMNLP 2026))                 | one scan, many texts [ECT-CLIP (EMNLP 2026), Section 1 Introduction]                                            | text encoder fixed, its vectors calculated once and stored |

The evidence on the benefit is mixed. The authors of HLIP found that larger batches still helped [Zhao et al. 2025a, Section 4.4 Ablation Study] in their own tests. The authors of COLIPRI exchanged larger batches for fewer steps [Wald et al. 2025b, Appendix 0.B Extended methods and ablations, ‘Other ablations’]. From batch 8 to batch 24, the probe hardly changed, whereas the zero-shot AUROC with short sentences fell from 0.669 [Wald et al. 2025b, Table 0.B.4] to 0.623 [Wald et al. 2025b, Table 0.B.4], a score that the authors call the noisiest of their development [Wald et al. 2025b, Appendix 0.B Extended methods and ablations, ‘Field of view and number of patches’]. R@5 moved the other way, from 0.226 at batch 8 to 0.250 at batch 16 [Wald et al. 2025b, Table 0.B.4]. The authors describe the number of scans seen as identical in all runs, and they prefer batches of medium size [Wald et al. 2025b, Appendix 0.B Extended methods and ablations, ‘Other ablations’]. At batch 32, R@5 and the zero-shot scores were lower than at batch 8, but by the steps listed in their table this run also saw only about half as many scans . These are single training runs. §2 gives a reason why a larger batch can be harmful for reports.

> **Calculation.** Scans seen in COLIPRI’s test of the batch size: Batch 8: 8 × 250,000 = 2.0 million; Batch 24: 24 × 62,500 = 1.5 million; Batch 32: 32 × 31,700 = 1.0 million

**To remember.** When two batch sizes are compared, multiply each by its number of steps. If the larger batch has seen fewer scans, a lower score does not show that the batch was too large.

### The text encoder

The text encoder decides which reports lie close together, and with this it decides what the image encoder is asked to distinguish. Many models use a small network trained on medical text. CT-CLIP uses CXR-BERT [Hamamci et al. 2024b, Developing the CT-CLIP model], which was developed for reports on chest radiographs, and which reads at most 512 tokens [Hamamci et al. 2024b, Developing the CT-CLIP model].

Pillar-0 uses instead a fixed language model with 8 billion parameters, against 79 million in its image encoder [Agrawal et al. 2025b, A.0 Pillar-0, ‘Pretraining pipeline’]. In the authors’ comparison on abdominal scans, the AUROC rose from 0.766 to 0.822 [Agrawal et al. 2025b, Section 2.6 Ablation Study] when this model took the place of a general text encoder with 125 million parameters [Agrawal et al. 2025b, Section 2.6 Ablation Study]. A fixed text encoder also permits the stored vectors of ECT-CLIP in the table above. It cannot be a general rule, however. With a different training method, the difference between text encoders was small (§6).

A text encoder can also learn too much from the form of the text. Because a findings section resembles a list, it tends to overfit to the order of the sentences and to style [Wald et al. 2025b, Section 3.2 Adapting CLIP to 3D radiology]. COLIPRI shuffles the sentences and shortens some of them for this reason.

**To remember.** Check two properties of a text encoder: whether it reads a whole report of your data, and whether it gives different vectors to the findings that you need to tell apart. What it merges, the image encoder is not asked to distinguish.

The loss as a bound on shared information

The contrastive loss is also known as InfoNCE [Radford et al. 2021, Section 2.3 Selecting an Efficient Pre-Training Method]. Minimising it raises a lower bound on the mutual information [Oord et al. 2018, Section 2.3 InfoNCE Loss and Mutual Information Estimation] between a scan and its report. Mutual information measures how much one of the two says about the other. The bound is

$$
I \ge \log B - \ell ,
$$

where $\ell$ is the mean loss. Because the loss cannot be negative, a batch of $B$ pairs can never certify more than $\log B$. For $B = 8$ this is 2.08, and for $B = 512$ it is 6.24. If a report describes several independent findings with their places, it can contain more than this.

The bound assumes that the other reports of the batch were drawn independently of the scan [Oord et al. 2018, Section 2.3 InfoNCE Loss and Mutual Information Estimation]. It says nothing about which part of the shared information is learned.

**To remember.** A small batch limits what a low loss can prove. Do not compare the training losses of two models with different batch sizes.

A loss that judges each pair alone

SigLIP replaces the choice among $B$ reports by $B \times B$ separate questions: does this report belong to this scan, yes or no? Each pair is judged without reference to the others [Zhai et al. 2023a, Abstract]. SPECTRE uses it for CT because it suits the many-to-many relation between scans and reports [Claessens et al. 2025, Section 4.2 Global Clinical Context Alignment], in the authors’ judgement. COLIPRI compared the two losses at a batch of 8 and preferred the original one. With the sigmoid loss, R@5 fell from 0.226 [Wald et al. 2025b, Table 0.B.4] to 0.162 [Wald et al. 2025b, Table 0.B.4], and the probe hardly changed.

The sigmoid loss does not remove the difficulty of §2. A normal report still counts as wrong for every other normal scan.

**To remember.** The sigmoid loss makes it easy to declare several reports correct for one scan. It brings little if this possibility is not used.

Diagnosis codes beside the reports

A hospital record contains more than the report. The Merlin model was trained on abdominal CT with diagnosis codes as labels, in addition to the reports [Blankemeier et al. 2024, Figure 1]. The 16,553 codes were mapped to 1,692 groups of diseases [Blankemeier et al. 2024, Section 4.2 Vision-Language-EHR Model]. In the authors’ comparison the reports accounted for most of the gain, and the codes for a modest addition [Blankemeier et al. 2024, Section 3 Discussion]. Other 3D networks without any text supervision, which the authors used as baselines, reached an F1 score 41% lower than the Merlin model, in relative terms [Blankemeier et al. 2024, Section 2.7 Alternative Architecture Experiments].

**To remember.** Codes describe the patient and not the scan. A code may name a disease that no CT can show, so check a code against the reports before you train on it.

**To remember.** Alignment teaches what distinguishes the reports of a batch. For a small finding, ask whether any other report in the batch would be confused with this one if the finding were ignored. If not, the loss did not require the encoder to see it.

## 2. Equal reports as false negatives

**In short.** The loss of §1 treats every report but one as wrong. If three reports in a batch say the same, each of the three scans has two further correct answers that count as errors. No encoder can bring the loss below a certain limit by representing the findings. To go lower, it has to learn differences that the reports do not state, such as the scanner or the wording. Word-for-word equal reports are rare in real data, but shared sentences are the rule, and larger batches contain more of both. The remedies change the target or the unit of text.

A pair that the loss treats as wrong although the text describes the scan correctly is called a false negative. In the constructed batch, reports 2, 4, and 7 are false negatives for each other’s scans.

### The lower limit of the loss

Suppose first that the three normal reports are word for word the same. The text encoder then gives them the same vector. Scan 2 has the same similarity to all three, and so do scans 4 and 7. Whatever the image encoder does, the three reports share the probability equally, and none of them can receive more than one third.

**The limit in the constructed batch.** Each of the three normal scans has a loss of at least ln 3 = 1.10, even if the encoder is perfect. The other five can reach zero. The batch loss therefore cannot fall below 0.41 . The same holds in the other direction, from the reports to the scans.

> **Calculation.** Lower limit with three equal reports among eight: Best probability for the own report: 1/3, so the loss is at least −ln(1/3) = 1.10; Mean over the scans: (3 × 1.10 + 5 × 0) ÷ 8 = 0.41; From the reports to the scans: the three probabilities add up to at most 1, so their losses add up to at least 3 × 1.10, and the mean is again 0.41

With $m$ equal reports in a batch of $B$ pairs the limit is

$$
\ell_{\min} = \frac{m}{B} \log m .
$$

It depends on the reports alone, and no better encoder, longer training, or larger data set changes it. If a batch contains several groups of equal reports, their limits add up.

**To remember.** Calculate the limit $(m/B) \log m$ for each group of equal reports in a typical batch of your own, and add the values. If the loss is already close to it, a better encoder will not lower it by representing the findings.

### Equal content in different words

In practice the three reports are seldom identical. One says “No pathology was detected”, another “Findings within normal limits”. Their vectors differ, and the strict limit no longer applies. The loss can now fall below 0.41.

An encoder that represents only the findings gives scans 2, 4, and 7 the same vector, since all three are normal. It cannot know which of three equivalent sentences was written for which scan, so on average its limit is still 0.41. To get below it, the encoder must use something that differs between the scans and is related to the words of the report but not to the findings. The type of scanner is one example, if one department always uses the same phrase, and the shape of the patient is another. In a small data set, the encoder can also memorise single pairs.

**The encoder of §1 has crossed the limit.** The normal scans of the constructed batch have losses of 0.44, 0.62, and 0.47, all below 1.10, and the batch loss is 0.20. We built this into the similarities: each scan is slightly more similar to its own report than to the other normal ones. The low loss looks like progress. Part of it consists of knowledge about the individual pair that is of no use for the next patient.

This reading of the loss was worked out by the authors of CorLIP. They call the limit the *semantic floor* [Gao et al. 2026, Section 3.3 Semantic Floor and Shortcut Incentives], and they argue that the longer training stays below it, the further the encoder moves away from the content [Gao et al. 2026, Section 3.3 Semantic Floor and Shortcut Incentives]. In their experiments the quality of the zero-shot classification first rose and then fell, while the training loss kept falling [Gao et al. 2026, Section 2 Observations]. A supervised classifier on the same images showed no such decline [Gao et al. 2026, Section 2 Observations]. These experiments used chest *radiographs*, simple X-ray images, from the data set MIMIC-CXR, and a set of artificial images. For CT there is one experiment with the abdominal Merlin data. There, too, the AUROC peaked at 0.679 and then lost about 0.05 while the loss kept falling [Gao et al. 2026, Section 5 Experiments].

**To remember.** Ask what connects a scan with its report apart from the findings, for example the scanner together with the usual phrases of a department. An encoder that learns such a connection lowers its loss and gains nothing for the next patient.

### How often reports repeat

Three of eight reports are more than one finds in a random batch. For CT-RATE, the authors of ULTRA counted the word-for-word repetitions (Yu et al. 2026). There are two sources. One examination has on average two reconstructions, and all share one report [Yu et al. 2026, B.2 Pretraining Settings, ‘False-Negative Reduction’]. And normal examinations of different patients are described by the same template: one text is shared by 120 patients [Yu et al. 2026, B.2 Pretraining Settings, ‘False-Negative Reduction’]. Among the training scans whose report is identical to that of another patient, 91% show none of the 18 abnormalities [Yu et al. 2026, B.2 Pretraining Settings, ‘False-Negative Reduction’] for which the data set has labels.

In a random batch of 128 volumes this gives 1.78 false negatives on average, and 7.04 in a batch of 256 [Yu et al. 2026, Table S3], counted over all pairs of a volume and the report of another volume. Doubling the batch multiplies them by four, because the number of such pairs grows with the square of the batch. If only the impression sections are compared, repetitions are about 11 times as common [Yu et al. 2026, B.2 Pretraining Settings, ‘False-Negative Reduction’].

These numbers are small, and the constructed batch exaggerates this side of the problem. The larger side is overlap. Two reports that are not identical usually agree on most statements, above all on what is absent.

**The effusion of the constructed scan in a larger batch.** In the validation set of CT-RATE, a pleural effusion is reported for 367 of 3,039 volumes [Wang et al. 2026a, Table 10], or 12%. If the training data were similar, a batch of 16 would contain about two other reports with an effusion, and a batch of 256 about 31 . The sentence “small left pleural effusion” describes the constructed scan as well as some of these patients. Each of their reports is nevertheless treated as entirely wrong for it.

> **Calculation.** Other reports with a pleural effusion: Share: 367 ÷ 3,039 = 0.121; Batch of 16: 15 × 0.121 = 1.8; Batch of 256: 255 × 0.121 = 30.8

**To remember.** Counting identical reports is not enough. Multiply the frequency of a finding by the batch size to estimate how many other reports in the batch also mention it.

### Larger batches

A larger batch offers more distinctions and more false negatives. CorLIP studied the balance on chest radiographs. With a batch of 1,024, the AUROC stayed near chance and the loss near the value of guessing [Gao et al. 2026, Section 2 Observations] throughout the training. The authors’ explanation is that a normal scan in a large batch meets very many correct reports. The part of the gradient that says “choose exactly this one among them” then outweighs the part that teaches the findings, whose share shrinks as the batch grows [Gao et al. 2026, Section 3.4 Batch-amplified Identity Pressure]. For photographs from the web the authors expect no such effect, because their captions rarely overlap [Gao et al. 2026, Section 2 Observations].

This does not contradict the good experience of HLIP with batches of 512 (§1). The point at which harm outweighs benefit depends on how often reports repeat, on the length of the training, and on the unit of text. COLIPRI tested batches of 8 to 32 on chest CT (§1), and none of the sources that we read has located this point there.

**To remember.** Do not take over a batch size from work on photographs. Their captions rarely overlap, and radiology reports usually do, so test several sizes on your own data.

### Remedies

Five kinds of remedy are in use. They differ in how much has to be known about the reports.

- **Avoid the clash.** The batch is composed so that only one reconstruction of an examination is drawn.
- **Remove.** Reports with the same findings are left out of the denominator. ECT-CLIP discards them [ECT-CLIP (EMNLP 2026), Entity Extraction and Concept Normalization] after mapping the findings of each report to a medical vocabulary.
- **Share the target.** Several reports count as correct. ULTRA treats every matching report in the batch as positive [Yu et al. 2026, Section 3.2 CT Vision-Language Pretraining with X-rays]. Without its measures against false negatives, the AUROC fell from 0.730 to 0.705 on CT-RATE and from 0.659 to 0.643 at an external hospital [Yu et al. 2026, Table 6], in single runs.
- **Grade the target.** The target is divided in proportion to the agreement of the findings. In OCP-CT, tested on CT-RATE, removing the graded targets lowered the AUROC from 0.845 to 0.812 [You and Chu 2026, Table in IV-D Ablation Study].
- **Change the unit of text.** The report is divided into sentences or single findings, and a text counts as correct for every scan that it describes.

**A shared target for scan 2.** Let its own report receive half of the target and each of the other normal reports a quarter. Report 4 now has a probability of 0.14 and a target of 0.25. The gradient changes its sign. Before, the loss pushed scan 2 away from report 4. Now it draws them together . Figure 1 shows both kinds of target.

> **Calculation.** Gradient at report 4, probability minus target, divided by the temperature: One correct report: (0.142 − 0) ÷ 0.07 = +2.0, pushed apart; Shared target: (0.142 − 0.25) ÷ 0.07 = −1.5, drawn together

In two experiments on CT, each by the authors of a method, the unit of text brought the larger part of the gain. In both, it was changed first. On the abdominal Merlin data, CorLIP reached 0.679 with whole reports, 0.758 with sentences, and 0.793 when the target was corrected as well [Gao et al. 2026, Section 5 Experiments]. About two thirds of the gain came from the division into sentences .

> **Calculation.** Two steps of the gain: Sentences: 0.758 − 0.679 = 0.079; Corrected target: 0.793 − 0.758 = 0.035; Share of the first: 0.079 ÷ 0.114 = 69%

STAT carried this further on chest CT, with fixed encoders and only a small trained layer between them (Durugöl et al. 2026). The AUROC on CT-RATE was 0.615 with whole reports [Durugöl et al. 2026, Table 2], 0.807 with sentences [Durugöl et al. 2026, Table 2], and 0.852 with single findings, each marked as present or absent [Durugöl et al. 2026, Table 2]. Comparing each finding with the patch features instead of one vector for the scan added 0.025, and 0.036 at an external hospital [Durugöl et al. 2026, Table 2]. The mark matters because a text encoder hardly separates a statement from its denial. The vectors of “no X” and “X” were more alike than those of two different findings [Durugöl et al. 2026, Section 3 Method].

On chest radiographs, CorLIP’s authors also tested each step alone, and there the order was reversed. At the best point of the training, whole reports with the usual target gave 0.661 [Gao et al. 2026, Table 5]. Sentences alone raised this to 0.682 [Gao et al. 2026, Table 5], and the corrected target alone to 0.773 [Gao et al. 2026, Table 5] or 0.741 [Gao et al. 2026, Table 5], depending on the program that reads the findings. The program with the higher value uses labels of the same kind as the test [Gao et al. 2026, Section 5 Experiments]. Which step helps more thus depends on the data.

Two reservations apply. The findings on which STAT trains include those of the test, and without them the result falls by 0.098 [Durugöl et al. 2026, Section 4.1 Zero-shot classification]. It is then closer to a classifier with labels from reports than to open matching. And division has a price. For Merlin it was essential for zero-shot classification, but slightly harmful for retrieval [Blankemeier et al. 2024, Section 3 Discussion], which needs the report as a whole.

**To remember.** Consider both dividing the reports into sentences or findings and correcting the target, and test each step alone as well. Division makes equal texts more frequent. Measure retrieval as well as classification, because the division can help one and harm the other.

Published remedies in comparison

| Method                           | Unit of text                     | What is done with equal content                                                                                                                             | Evidence, by the authors                                                                                             |
|:---------------------------------|:---------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------|
| fVLM (Shui et al. 2025)          | one organ                        | organs not mentioned count as normal, and normal organs count as equal                                                                                      | with organ alignment, AUROC +0.078 [Shui et al. 2025, Section 4.4 Analysis of Our Framework], abdomen, not separated |
| COLIPRI (Wald et al. 2025b)      | report and single sentences      | each scan also chooses between a sentence and its denial [Wald et al. 2025b, Section 3.2 Adapting CLIP to 3D radiology, ‘Closing the zero-shot domain gap’] | AUROC with short sentences 0.741 without, 0.817 with [Wald et al. 2025b, Table 3]                                    |
| ECT-CLIP (ECT-CLIP (EMNLP 2026)) | findings in a medical vocabulary | removed                                                                                                                                                     | whole method only                                                                                                    |
| OCP-CT (You and Chu 2026)        | one organ                        | graded target                                                                                                                                               | 0.812 without, 0.845 with                                                                                            |
| CorLIP (Gao et al. 2026)         | sentence                         | every text that agrees with the scan is correct                                                                                                             | Merlin data 0.758 without, 0.793 with                                                                                |
| ULTRA (Yu et al. 2026)           | report                           | equal reports are all correct                                                                                                                               | 0.705 without, 0.730 with                                                                                            |
| STAT (Durugöl et al. 2026)       | single finding                   | present, absent, not mentioned, uncertain                                                                                                                   | names without the mark 0.851, with it 0.877                                                                          |

The rows use different data, encoders, and tests, and no source that we read compares the remedies under one setting. Whether two texts count as equal is itself a choice. If “left pleural effusion” and “right pleural effusion” count as the same, the model is rewarded for ignoring the side. The authors of CorLIP conclude that no single level of detail is best for all tests [Gao et al. 2026, Section 4 Mitigation: Approximating the Compatibility Reference].

**To remember.** Before you correct the target, write down which differences the model must keep. Side, size, and number should make two findings unequal if the reports of the final model are to state them.

**To remember.** Watch the test score and not only the loss. If the loss falls below the limit set by the equal reports while the score on held-out scans declines, stop the training or correct the target. More data does not change the limit, although it makes it harder to memorise single pairs.

#### The share of the useful gradient (research level)

At the start of training, all $B$ reports have the probability $1/B$. For a scan with $m$ correct reports, the gradient consists of two orthogonal parts. One moves the probability from the wrong reports to the $m$ correct ones, and its squared length is $1/m - 1/B$. The other moves it from the $m$ correct reports to the single one that was paired, and its squared length is $1 - 1/m$. The useful share is

$$
\frac{1/m - 1/B}{(1/m - 1/B) + (1 - 1/m)} = \frac{1/m - 1/B}{1 - 1/B} = \frac{B - m}{m\,(B - 1)} .
$$

This is the result of CorLIP written in our symbols. In the constructed batch, 24% of the squared gradient of a normal scan is useful. If the same three eighths of a batch of 1,024 were normal, it would be 0.16% . If $m$ stays fixed while $B$ grows, the share approaches $1/m$ and does not vanish. The harm therefore comes from content that recurs in a fixed proportion of all reports, not from the size of the batch as such.

> **Calculation.** Useful share of the gradient for a normal scan: B = 8, m = 3: (8 − 3) ÷ (3 × 7) = 0.24; B = 1,024, m = 384: (1,024 − 384) ÷ (384 × 1,023) = 0.0016

**To remember.** By this calculation, a larger batch reduces the useful share strongly only if equal content grows with it. Before enlarging a batch, count what share of the reports agrees with a typical normal scan.

## 3. Alignment by organ

**In short.** One vector for a whole scan is an average over thousands of tokens, of which a small nodule touches only a few. Alignment by organ compares the lung with the sentences on the lung, the heart with those on the heart, and so on. This makes the share of a small finding larger, but it also makes false negatives more frequent, since two patients can agree in one organ and differ in all others. The regions come from organ outlines or from learned queries. Learned queries do not by themselves look at the right organ, and outlines used only during training can correct this.

### Small findings in an average

**The nodule in one vector.** The nodule of 6 mm lies inside a single token of the 13,824. Suppose that the encoder marks this token clearly and that the vector of the scan is the mean of all tokens. The marked token then enters with a weight of 1/13,824, or 0.007%. Let the lungs have a volume of 5 litres, a round value that we chose. They fill about 1,221 tokens, and in a mean over the lungs the same token has a weight of 0.08%, eleven times as much .

> **Calculation.** Weight of one token in the mean: One token: 16 × 16 × 16 mm = 4.096 ml; Whole scan: 1 ÷ 13,824 = 0.007%; Lungs: 5,000 ml ÷ 4.096 ml = 1,221 tokens, and 1 ÷ 1,221 = 0.082%; Ratio: 13,824 ÷ 1,221 = 11.3

Figure 2 shows the three regions over which one could average.

**Figure 2.** One layer of the constructed scan with 24 × 24 tokens. The coloured tokens belong to the region over which the mean is taken, and the outlined token contains the nodule. The right side of the patient is on the left, as usual in radiology. The bar shows the weight of this token. A smaller region gives a small finding a larger weight. *Try:* choose the region. *Simplified:* the outlines are drawn, the volumes of 5 litres for the lungs and of a quarter of this for the lower lobe are chosen by us, and self-attention, which can spread information on the nodule to other tokens, is left out.

The calculation assumes a plain mean. Attention can give the marked token a larger weight, and self-attention can carry its content to its neighbours. Both have to be learned, and the loss of §1 rewards this only if the nodule helps to choose the report. The mean is therefore not a proof of blindness. It shows how strong the signal of a small finding must become before one vector contains it.

**To remember.** Estimate the weight of a finding that lies inside one token as one divided by the number of tokens in the mean. The result shows how strong its signal has to become, and not that the encoder is blind to it.

### Regions from organ outlines

The program TotalSegmentator outlines 104 structures in a CT scan [Wasserthal et al. 2022, Materials and Methods] without human help. fVLM groups them into 36 regions [Shui et al. 2025, Section 3.1 Data Pre-processing], and a language model divides each report into sentences for the same regions [Shui et al. 2025, Section 3.1 Data Pre-processing]. The contrastive loss is then calculated for each region separately (Shui et al. 2025). The lungs of scan 1 are compared with the lung sentences of all reports in the batch.

This makes false negatives more frequent, for two reasons. Two patients who differ as a whole can have the same disease of one organ [Shui et al. 2025, Section 3.3 Reducing false negatives in image-report pairs]. And an organ is normal more often than a whole patient. In the abdominal data of fVLM, only 0.2% of the scans were normal throughout [Shui et al. 2025, Section 3.3 Reducing false negatives in image-report pairs], but the number of normal cases rises substantially when each organ is counted by itself [Shui et al. 2025, Section 3.3 Reducing false negatives in image-report pairs]. The remedies of §2 are thus more necessary with organs than without. fVLM treats all normal examples of an organ as equal.

**The batch by organ.** For the heart, scans 2, 4, 5, 7, and 8 of the constructed batch all have a normal heart. Scans 3 and 6 both have an enlarged heart. Five entries are now equal, and so are two others, and the limit of the loss rises from 0.41 to 1.18 . For the lungs, scan 1 is the only one with a nodule on the right, and its nodule no longer competes with the calcium and the fluid around the heart.

> **Calculation.** Limit for the heart: Five normal and two enlarged hearts among eight: (5 × ln 5 + 2 × ln 2) ÷ 8 = 1.18

On its own abdominal test set, fVLM reached an AUROC of 0.813 against 0.684 for plain alignment [Shui et al. 2025, Section 4.2 Zero-shot Abnormality Detection]. On chest CT, trained on CT-RATE, it reached 0.778 against 0.704 for CT-CLIP [Shui et al. 2025, Table 2], both on the scans of CT-RATE that are kept for testing. These values cover 16 of the 18 findings [Wald et al. 2025b, Section 5.2 Zero-shot classification]. Enlarged lymph nodes and medical devices are left out, because they belong to no organ. The method needs the outlines when it is used, not only in training [Wald et al. 2025b, Table 2], and where the outline fails, so does the comparison.

**To remember.** If you compare by organ, count the equal texts again for each organ. A normal organ is more frequent than a normal patient, so plan the alignment by organ together with a remedy for equal content.

### Regions from learned queries

ConQuer replaces the outlines by learned queries. It has one query for each of 102 anatomical concepts [Khlaut et al. 2026a, Section 4.1 Experimental Setup], and each query collects information from the tokens by attention [Khlaut et al. 2026a, Section 3.2 Concept-Level Contrastive Pretraining]. Its result is compared with the part of the report that treats this concept (Khlaut et al. 2026a). No outline is needed at any time. With the main image encoder of the paper, the probe improved on all four test sets, for example from 0.855 [Khlaut et al. 2026a, Table 2] to 0.864 on CT-RATE [Khlaut et al. 2026a, Table 2]. With a plain vision transformer the gain was smaller and not consistent [Khlaut et al. 2026a, Section 4.2 Findings Classification].

For a small finding the query itself adds little. In the encoder trained with ConQuer, the AUROC for the lung nodule was nearly the same without and with the vectors of the queries (0.727 and 0.730) [Khlaut et al. 2026a, Table 11]. The alignment tells the query only that the finding belongs to the lung, and not where in the lung the nodule lies.

A query does not have to look at its organ either. A later study by the same group measured this. In the model trained with ConQuer, the strongest attention of a query lay inside its organ in only 5.2% of the scans [Khlaut et al. 2026b, Section 5.4 Analysis of query grounding]. The query for the heart can satisfy the loss from any region that happens to be related to the text on the heart.

**To remember.** The name of a query does not tell where it looks. Ask in how many scans its strongest attention lies inside the organ before you treat its output as a description of this organ.

### Outlines as a target of training

Jolia 2 uses the outlines in a third way, namely as targets in training, but not when the model is used [Khlaut et al. 2026b, Abstract]. Two terms use the outlines. One rewards each query for attending to its organ. The other asks the patch features to reproduce the outlines. The outlines come from a program [Khlaut et al. 2026b, Abstract]. With the first term, the strongest attention lay inside the organ in 91.5% of the scans [Khlaut et al. 2026b, Section 5.4 Analysis of query grounding]. This is close to what the term asks for and therefore no independent proof. More informative are the tests of findings and outlines with the encoder fixed. The full method also learns finding labels from the reports and adds self-supervision on images (§5). Averaged over five image encoders, it gained 0.018 in AUROC and 0.030 in Dice over ConQuer [Khlaut et al. 2026b, Section 1 Introduction]. When the parts were added one by one, the outlines gave most of the gain and self-supervision very little [Khlaut et al. 2026b, Section 5.3 Incremental ablation]. For one of the five, the AUROC rose by only 0.003, and it fell on two of four test sets [Khlaut et al. 2026b, Section 5.2 Backbones].

Rough outlines suffice for much of this. With a box or a single point for each organ, about two thirds of the gain for findings remained, and with boxes at random places almost none [Khlaut et al. 2026b, Section 1 Introduction]. What helps is thus the information on where an organ is, not its exact border.

**To remember.** If a model was trained to look at an organ, good attention maps are no independent proof. Judge the benefit by a task that this term does not train, such as the recognition of findings.

### The side of a finding

“Right” and “left” are a hard case for alignment. A sentence with the wrong side differs from the correct one by one word, and in the batch of §1 the side is never needed to find the right report, because the reports differ in other findings as well. ORGANIC-3D separates the two lungs into different regions and adds a term for this case. Half of the sentences that name a side are also paired with a mirrored copy of their scan [Liu et al. 2026b, Section 4.2 Implementation details and baselines, ‘Training’], and for the mirrored scan the sentence with the opposite side must score higher [Liu et al. 2026b, Section 3.2 ORGANIC-3D encoder, ‘Encoder training losses’].

The authors tested the side separately. The model receives a scan and two sentences that differ only in the side, so 50% is chance. On CT-RATE, the public encoders reached between 49.5% [Liu et al. 2026b, Table 1] and 65.7% [Liu et al. 2026b, Table 1], and the authors’ own model 76.9%. Lecture 2.2 describes the measured results on side in detail. For training, the order of the steps is instructive. Further training of the encoder alone changed the score from 51.0% to 52.7% [Liu et al. 2026b, Table 4], and separate queries for the organs raised it to 68.7% [Liu et al. 2026b, Table 4]. Assigning each sentence to the query of its organ brought 74.9% [Liu et al. 2026b, Table 4], and the special losses, including the one for mirrored scans, the last two points [Liu et al. 2026b, Table 4]. On abdominal scans only the separate queries helped. On chest CT, most of the gain thus came with the step that separates left and right. This step introduced the organ queries as a whole, so the share of the separation itself is not known.

A related detail is easily overlooked. Many recipes mirror the training scans at random, as is usual with photographs. SPECTRE mirrors along each axis with a probability of one half [Claessens et al. 2025, Section 4.1 Self-Supervised Local Representation Learning] in its first stage, which uses no reports. If a scan is mirrored in a stage that uses the reports, “left” and “right” in the text have to be exchanged as well. Otherwise the text is wrong for every mirrored scan that has a finding on one side. fVLM, for example, mirrors scans at random while it is aligned with reports [Shui et al. 2025, A.2 Implementation Details], and its paper does not say along which axis, or whether the words are exchanged.

**To remember.** Search a training recipe for random mirroring and note the axis and the stage. If left and right are mirrored at a stage that uses reports, the two words have to be exchanged in the text as well.

Results of alignment by organ, for looking up

| Method                        | Regions                                                                                               | Outlines needed     | Result of the authors                                                                                                                                                          | Test                                                                                  |
|:------------------------------|:------------------------------------------------------------------------------------------------------|:--------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------|
| CT-GLIP (Lin et al. 2024a)    | 104 organs [Lin et al. 2024a, Section 2.2 Superiority of CT-GLIP in Zero-shot Evaluation]             | in training and use | F1 0.490 for abnormalities [Lin et al. 2024a, Table 1] against 0.339 with plain alignment [Lin et al. 2024a, Table 1], the convolutional of two networks, averaging not stated | own data                                                                              |
| fVLM (Shui et al. 2025)       | 36 groups                                                                                             | in training and use | 0.778 against 0.704 for CT-CLIP                                                                                                                                                | CT-RATE, zero-shot                                                                    |
| OCP-CT (You and Chu 2026)     | lung, heart, oesophagus, aorta [You and Chu 2026, V Discussion and Limitations, ‘Limitations’]        | in training and use | 0.845 against 0.764 with whole scans only [You and Chu 2026, Table in IV-D Ablation Study]                                                                                     | CT-RATE, encoder first trained on labels [You and Chu 2026, III-G Training Objective] |
| ConQuer (Khlaut et al. 2026a) | 102 queries                                                                                           | no                  | 0.864 against 0.855 with whole scans only                                                                                                                                      | CT-RATE, probe                                                                        |
| ORGANIC-3D (Liu et al. 2026b) | 16 groups, left and right separate [Liu et al. 2026b, Section 3.2 ORGANIC-3D encoder, ‘Architecture’] | in training only    | 0.877 against 0.864 for the same encoder without the additions [Liu et al. 2026b, Table 1]                                                                                     | CT-RATE                                                                               |
| Jolia 2 (Khlaut et al. 2026b) | queries, guided by outlines                                                                           | in training only    | AUROC +0.018 and Dice +0.030 over ConQuer                                                                                                                                      | mean of five image encoders                                                           |

The rows cannot be ranked. They differ in the test, the training data, the image encoder, and the use of labels. The differences inside a row are more reliable where the authors changed one part of their own model. The row of fVLM compares with the model of another team, and those of ORGANIC-3D and Jolia 2 add several parts at once.

**To remember.** Read such a table by rows. A gain over the method’s own baseline tells more than a lead in the column. A gain of about 0.01 in a single training can still be chance.

**To remember.** Alignment by organ helps when the report names the organ and a program can find it. It does not tell the model where in the organ a finding lies. For small nodules, plan for a further source of supervision, such as marked positions.

#### Loss terms that test the organ (research level)

ORGANIC-3D uses a further term that is close to a test. The organ of a finding is erased from the training scan and filled with the value of fat or soft tissue [Liu et al. 2026b, Section 3.1 Image-text alignment tasks, ‘Organ dependence’], and the score of the finding must then move to a base value, which starts from the frequency of the finding in the training scans [Liu et al. 2026b, Section 3.2 ORGANIC-3D encoder, ‘Encoder training losses’]. A model that recognises an effusion from other signs elsewhere in the scan is penalised. The effect is measured as the fall of the AUROC when the organ of the finding is erased, minus the fall when a control organ is erased [Liu et al. 2026b, Section 3.1 Image-text alignment tasks, ‘Organ dependence’]. On CT-RATE it grew from 0.135 to 0.285 [Liu et al. 2026b, Table 4] with the additional terms. The authors note that an erased organ is not the same as a healthy one [Liu et al. 2026b, Section 2.3 Interventional learning in VLMs]. Since the model is trained on the same operation that is used to test it, the test has to be repeated with another operation before the result counts as evidence of understanding.

**To remember.** A model that is trained on an edited image must be tested with a different edit. Otherwise the test measures whether the model recognises the edit.

## 4. Masked modelling

**In short.** Masked modelling hides most patches of a scan and trains the encoder to restore them. It needs no report, so every scan in an archive can be used, and small crops at fine resolution are sufficient. The objective rewards what is large and predictable from its surroundings. A small nodule is neither, and an error on it costs almost nothing. In the comparisons that we found, encoders trained in this way were good at outlines. At recognising findings they were weaker than encoders aligned with reports in two studies, and equal in a third, in which masked modelling had additional scans.

### Hiding and restoring

A masked autoencoder, or MAE, hides a random part of the patches and learns to restore their values [He et al. 2021, Abstract]. The encoder receives only the visible patches. A small second network, the decoder, receives the encoded patches and the positions of the hidden ones, and predicts the missing voxel values. The loss is usually the mean squared error on the hidden patches. After the training the decoder is discarded.

The hidden share must be large. If only a few patches were missing, the network could fill them by interpolation between their neighbours. For photographs, about 75% [He et al. 2021, Abstract] is a common choice. For CT, the developers of COLIPRI found 75% [Wald et al. 2025b, Appendix 0.B Extended methods and ablations, ‘Vision-only optimisations’] best, and those of nnFoundation 80% for their transformer [Harsy et al. 2026, Section 5.1 MAE Optimization].

Hiding also saves computation, because the encoder processes only the visible tokens. For the grid of the series, a quarter of 13,824 is 3,456 tokens, and the cost of attention, which grows with the square of the number, falls to about 6% . The saving holds for transformers. A convolutional network calculates the hidden places as well. In one comparison, hiding 80% lowered the memory of a transformer by 40% and that of a convolutional network not at all [Wald et al. 2025a, Section 1 Introduction].

> **Calculation.** Cost of the encoder with 75% hidden: Visible tokens: 0.25 × 13,824 = 3,456; Attention: 0.25 × 0.25 = 0.0625, or about 6% of the full cost

A second advantage concerns the extent of the input. A report describes the entire examination, so alignment has to show the encoder the entire examination as well. The restoration of hidden patches has no such constraint. COLIPRI therefore trains the masked objective on smaller parts of the scan, at 1 mm as well as at 2 mm [Wald et al. 2025b, Section 3.4 Expanding available data through vision-only self-supervision]. This is a practical reason to combine the two objectives: the masked one can use scans without a report and detail that would be too expensive for the whole scan.

**To remember.** Ask for the type of network before you count on a saving from hidden patches. A transformer leaves the hidden tokens out, whereas a convolutional network calculates them as well.

### What the objective rewards

The loss is a mean over all hidden voxels, and it counts each voxel equally. What occupies much space or has strong contrast dominates it, whatever its importance for the patient.

**The nodule as a restoration error.** Suppose that the token with the nodule of 6 mm is hidden, and that the network fills it with plain lung. The nodule fills 2.8% of the token (see Lecture 1.1 §6), so 97.2% of the volume is restored correctly, and the nodule is missed completely. Nothing in the visible surroundings announces the nodule, so plain lung is also the best guess. The network is not asked to do better, and no longer training changes this. If the token is visible, on the other hand, the encoder may use the nodule or ignore it, since it hardly helps to restore anything else.

The small pleural effusion is in a different position. It extends over several tokens, so a visible part of it helps to restore a hidden one, and the objective rewards the encoder for recognising it.

**To remember.** For each finding that matters to you, estimate how much of a token it fills and whether its surroundings announce it. If it is small and nothing announces it, the restoration gives the encoder hardly any reason to represent it.

### Evidence from CT

The largest comparison of objectives without reports comes from the developers of nnFoundation. Independent teams optimised MAE, self-distillation (§5), and contrast between images (§5) on about 630,000 volumes [Harsy et al. 2026, Section 4.2 Controlled benchmarking motivates a complementary model set], with the same budget for each. On nine development tasks, MAE came out ahead [Harsy et al. 2026, Figure 6]. In detail the picture is less uniform. A convolutional network with MAE was best of all at segmentation and worst at classification, with an AUROC of 0.65 [Harsy et al. 2026, Table 40] against 0.71 for the same network with contrast between images [Harsy et al. 2026, Table 40]. A transformer with MAE, on the other hand, was the best of all at classification, with 0.73 [Harsy et al. 2026, Table 40]. The weakness thus belongs to the combination of network and objective, and not to MAE alone. The classification results rest on two data sets, and most of their intervals overlap widely. The whole collection of the project is mostly MRI, and alignment with reports was not among the candidates.

The final models of the same project also give a warning about segmentation. In a comparison on 34 data sets, no other pretrained model was better than nnU-Net [Harsy et al. 2026, Large-scale pretraining establishes strong transferable representations], a method that is trained from the beginning on each data set. The project’s own convolutional model exceeded it by 0.019 in Dice. For classification, four pretrained models lay between 0.739 and 0.749 [Harsy et al. 2026, Large-scale pretraining establishes strong transferable representations] in mean AUROC, although their objectives differ.

For findings in the chest, a small experiment within the study of JECT is closer to our question. With the same encoder and the same scans of CT-RATE, an MAE reached a probe AUROC of 0.772 [Ko et al. 2026, S4 Testing the context shortcut, ‘A fixed pixel target’], and alignment with the reports 0.811 [Ko et al. 2026, Table 2]. §6 returns to this comparison, and to a study in which the difference disappeared.

**To remember.** Quote a result on masked modelling only together with the network and the task. In one comparison, the same objective came first with one network and last with another on the same classification tests, although most of the intervals overlapped.

Hiding patches during alignment

Patches can also be hidden while the encoder is aligned with reports. This is a means to save memory and not an objective of its own, since nothing is restored. For photographs, hiding half of the patches halves the cost of the image encoder and allows a batch of twice the size [Li et al. 2022a, Section 3 Method, ‘Image masking’]. HLIP hid a quarter of the patches for scans of the head [Zhao et al. 2025a, Section 3.2 Implementation], but none for CT-RATE [Zhao et al. 2025a, Section 4.3 Chest CT]. For the nodule of the constructed scan the danger is evident. If its token is hidden, the report still mentions a nodule that the encoder cannot see.

**To remember.** Hide patches during alignment only if the findings of interest cover many tokens. For nodules, save memory in another way.

**To remember.** Masked modelling is a way to use scans without reports and at fine resolution. Expect features for anatomy and outlines from it. The objective itself gives almost no reward for small abnormalities, so test for them before you rely on such an encoder.

## 5. Self-distillation and contrast between images

**In short.** An encoder can also be trained to give the same answer for different views of one image. In self-distillation, the answer is set by a slowly changing copy of the encoder itself. Such training can collapse, which means that every image receives the same answer, and two opposite corrections prevent this. The choice of the views decides what the encoder is asked to ignore. For CT, views that contain only air, mirrored views, and small crops without the lesion are the critical cases. Other methods contrast crops with each other, or predict the features of hidden regions.

### Student and teacher

In self-distillation, two copies of the encoder see different views of one image. The *student* is trained to predict the output of the *teacher* [Caron et al. 2021, Section 1 Introduction]. The teacher is not trained. Its weights are a running mean of the weights of the student. The method is called DINO, and no other image serves as a wrong answer. The false negatives of §2 do not occur.

The output is a distribution over many learned categories without names, called prototypes. A typical number is 65,536 [Moreno-Aguado et al. 2026, Section 4.2 Pre-training Strategy, ‘4.2.1 Model Architecture’]. The student sees small crops, and the teacher sees large ones. To predict the teacher’s answer from a small crop, the student has to recognise which larger whole the crop belongs to.

The task has an easy solution that is useless: teacher and student give the same answer for every image. This is called collapse. It has two forms. Either all images are assigned to one prototype, or every image is spread evenly over all of them. In both cases the student can match the teacher without looking at the image, and the output says nothing about it.

DINO uses two corrections, each of which prevents one form and promotes the other. *Centring* subtracts a running mean of the teacher’s outputs. It prevents one prototype from dominating, but favours the even spread [Caron et al. 2021, Section 3.1 SSL with Knowledge Distillation, ‘Avoiding collapse’]. *Sharpening* uses a low temperature for the teacher and has the opposite effect. Figure 3 shows the balance.

**Figure 3.** The teacher’s output for eight images over 16 prototypes. With both corrections, each image selects a prototype clearly, and different images select different ones. Without centring, all images select the first prototype. At a high temperature, no image selects any. *Try:* switch the centring off, then switch it on again and raise the temperature. *Simplified:* the scores are chosen by us, with one prototype that all images favour, and real models use thousands of prototypes.

The spread of the answers can be measured by the entropy, once for each image and once for the mean over all images. A healthy teacher has a low entropy for each image and a high one for the mean . The two values are worth recording during training, since the loss alone is hard to read. It is near zero if one prototype takes all images, which looks like success, and it stays near the logarithm of the number of prototypes if the spread is even.

> **Calculation.** Entropies in the figure, at most ln 16 = 2.77: Both corrections: 0.00 for each image, 2.08 = ln 8 for the mean, so eight images use eight prototypes; Without centring: 0.00 and 0.00, one prototype for all; Centring with temperature 1: 2.52 for each image, close to the even spread

**To remember.** Record two entropies of the teacher during the training, one for each image and one for the mean over all images. The first should stay low and the second high. A low loss alone does not show this.

### From one vector to patch features

DINO trains one vector for each view. For segmentation and for a language model, the patch features matter more. Later versions therefore add a second task. In iBOT, some patches of the student’s view are hidden, and the student predicts the teacher’s output for these patches [Zhou et al. 2021, Abstract]. This resembles §4, but the target is a feature and not a voxel value. DINOv2 combines both tasks (Oquab et al. 2023). DINOv3 adds a correction for long training, during which the patch features become worse while the single vector still improves [Siméoni et al. 2025, Abstract]. It holds the similarities between the patches of an image close to those of an earlier version of the model [Siméoni et al. 2025, Section 4.2 Gram Anchoring Objective].

Many CT encoders use one of these versions. The folded table lists them.

**To remember.** In a long training, test the patch features at intervals and not only the single vector. The patch features can become worse while the single vector still improves.

### Views of a CT scan

The encoder is asked to give one answer for all views of a scan. Whatever differs between the views is thereby declared unimportant. For photographs, the usual views are random crops, mirrored images, and changed colours. For CT, each of these choices needs a separate decision. What follows on crops without the lesion, on mirrored views, and on grey values is our own conclusion from the objective. In the sources that we read, we found no experiment that varied these views and then measured the side of findings or the detection of fluid.

- **Crops.** A small crop of the upper lung and a large crop of the whole chest shall receive the same answer. For a nodule outside the small crop this is impossible, so the objective favours what every part of the scan reveals, such as the general state of the lung. SPECTRE uses two large and eight small views of each scan [Claessens et al. 2025, Section 4.1 Self-Supervised Local Representation Learning].
- **Empty crops.** Much of a scan is air outside the body. Curia-2, which works on single slices, discards slices with more than half background and allows at most 70% background in a crop [Saporta et al. 2026, Section 2.1 Large-scale Pre-training, ‘Content-Aware Cropping’]. Before this rule was introduced, training at half the image size had collapsed [Saporta et al. 2026, Section 3.2 Ablation Study]. The rule raised the mean score over ten tasks from 46.9 [Saporta et al. 2026, Table 2] to 81.5 of 100 [Saporta et al. 2026, Table 2]. That empty crops were the reason is the authors’ assumption [Saporta et al. 2026, Section 3.2 Ablation Study].
- **Mirrored views.** If a scan and its mirror image shall receive the same answer, the encoder is asked to ignore the side (§3). The heart still shows it, but the loss gives no reason to use this.
- **Changed grey values.** Random changes of the HU interval make the encoder tolerant of different settings. They also give it a reason to neglect the absolute value, which separates fluid from soft tissue (see Lecture 1.1 §3).

**The four findings under these views.** The coronary calcification lies in one or two tokens near the heart. Most small crops do not contain it, and the student cannot be asked for it. The effusion beside the left lung reaches over several tokens, but its side brings no reward if mirrored views count as equal. The nodule suffers from both. None of the four findings is excluded from being learned. The objective gives little reward for them, and none for the side if mirrored views count as equal.

**To remember.** Before the training starts, look at the crops of some scans with a known lesion. Count those that are mostly air and those that miss the lesion, since neither kind gives the encoder a reason to represent it.

### Predicting features

A joint-embedding predictive architecture, or JEPA, hides regions of an image and predicts their features instead of their voxels [Assran et al. 2023, Abstract]. The model is thus not forced to describe noise. The authors of JECT examined what this means for findings in chest CT. The best prediction for a hidden region is what the surroundings suggest, and this is usually normal anatomy. A finding that the surroundings do not announce gives the encoder no signal to learn it [Ko et al. 2026, Section 1 Introduction]. This is the argument of §4 for the nodule, carried over to features.

They tried two uses of the report. If the report is given to the network as an aid for the prediction, the prediction improves, but the encoder gains little [Ko et al. 2026, Section 1 Introduction], because the text now supplies the finding. If the encoder must instead predict the report from the image, it has to represent the finding. Small findings were then separated from normal tissue with an AUROC of 0.89 [Ko et al. 2026, S4 Testing the context shortcut, ‘Small findings’] instead of 0.77 [Ko et al. 2026, S4 Testing the context shortcut, ‘Small findings’]. This suggests a question for other methods: is the output of the encoder compared with the report, as in §1 and here, or may the network simply read the report? In the second case the encoder may gain little.

**To remember.** If a method that predicts features also uses reports, find out whether the report is given as an aid or has to be predicted. An aid already supplies the finding, so the encoder has little reason to represent it.

### Contrast between images

The contrastive loss of §1 also works without text. Two crops of one image form the correct pair, and crops of other images are the wrong answers (Chen et al. 2020). For CT, the other images are a poor source of wrong answers, because chests resemble each other. CT-FM therefore takes the wrong answers from other places in the same scan [Pai et al. 2025, Pre-training of the CT Foundation Model]. VoCo uses the fact that organs have similar positions in all patients [Wu et al. 2024a, Figure 1]: the encoder predicts to which place in the body a crop belongs [Wu et al. 2024a, Section 1 Introduction]. Both methods teach where a crop lies. Neither gives a reason to represent an abnormality at this place.

**To remember.** For a contrast without text, look first at where the wrong answers come from. If they are other places in the body, the encoder is trained to recognise positions, and a disease at a position brings no reward.

### Training on outlines

Organ outlines can also serve as the objective itself. SuPreM was trained to segment 9,262 abdominal CT scans with 25 marked structures [Li et al. 2025a, Abstract]. An early result of its authors shows the value of such data: 21 marked scans transferred about as well as 5,050 scans without marks [Li et al. 2025a, Abstract], measured on segmentation.

The transfer is tied to the task. The authors of TAP-CT tested public encoders without further training of the encoder (Veenboer et al. 2025). Their segmentation test has five data sets, four of them on organs or tumours of the abdomen [Veenboer et al. 2025, Table 2]. There, SuPreM was second of the public models with a mean Dice of 0.38 [Veenboer et al. 2025, Table 2]. First, with 0.49 [Veenboer et al. 2025, Table 2], was Curia, which had been trained by self-distillation. In classification, SuPreM fell behind the others [Veenboer et al. 2025, Section 4.3 Classification, ‘4.3.1 Analysis’], and there the order changed from task to task. For the malignancy of nodules in the data set LUNA25, a third model, VISTA3D, was ahead with 0.87 [Veenboer et al. 2025, Table 4], with Curia at 0.86 [Veenboer et al. 2025, Table 4], a difference hardly larger than the spread between repeated runs. SuPreM and VISTA3D had also seen some of the segmentation data sets in their training [Veenboer et al. 2025, Table 2]. A statement such as “the strongest public encoder” therefore has no meaning without the task.

**To remember.** Choose a public encoder by its result on the task that you need, not by its place in another test. Check also whether the test data were part of its training.

CT encoders trained by self-distillation, for looking up

| Encoder                                      | Form                            | Training data                                                                                                    | Special features                                                                                                                                                              |
|:---------------------------------------------|:--------------------------------|:-----------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| SPECTRE, first stage (Claessens et al. 2025) | 3D                              | public CT, mostly chest                                                                                          | DINO, iBOT, and a term that spreads the features, without the correction for long training [Claessens et al. 2025, Section 4.1 Self-Supervised Local Representation Learning] |
| VoxForge (Anirudh and Thiagarajan 2026)      | 3D                              | 235,000 public volumes [Anirudh and Thiagarajan 2026, Section 3.1 Pretraining data]                              | MRI first, then CT, 216 hours on 64 graphics cards [Anirudh and Thiagarajan 2026, Section 3.2 Model, objective and staged pretraining]                                        |
| VoxelFM (Moreno-Aguado et al. 2026)          | 3D                              | more than 137,000 public CT studies [Moreno-Aguado et al. 2026, Section 4.1 Dataset preparation]                 | half of the patches hidden in the second task                                                                                                                                 |
| TAP-CT (Veenboer et al. 2025)                | 2D, 3D, and slices in a 3D crop | 105,000 volumes of one institution [Veenboer et al. 2025, Section 1 Introduction]                                | the 3D model took 26 times as long to train as the 2D one [Veenboer et al. 2025, A.2 GPU Hours]                                                                               |
| Curia (Dancette et al. 2025)                 | 2D                              | more than 200 million slices from 150,000 CT and MRI examinations [Dancette et al. 2025, Section 1 Introduction] | slices of 512 × 512 pixels                                                                                                                                                    |
| Curia-2 (Saporta et al. 2026)                | 2D                              | the data of Curia                                                                                                | slices of 256 × 256 pixels first, 512 × 512 at the end, rule on empty crops                                                                                                   |
| FlexiCT, first two stages (Li et al. 2026a)  | 2D, then 3D                     | 266,227 public volumes [Li et al. 2026a, Section 1 Introduction]                                                 | starts from a model for photographs                                                                                                                                           |

**To remember.** If a language model shall read the patch features, prefer an encoder that was trained with a task on patches. Check this in the paper, since the names DINO, DINOv2, and DINOv3 are used loosely.

A model for photographs as the teacher

The teacher need not be a copy of the student. Manekko applies a fixed model for photographs to the slices of a scan in three directions, and trains a 3D encoder to reproduce its features [Vaish et al. 2026, Abstract]. No collapse is possible, because the target is fixed. On nine segmentation data sets of MRI, with the same training volumes for all methods, the encoder reached a mean Dice of 0.731 without further training, against 0.720 for MAE [Vaish et al. 2026, Section 4.2 Results]. A smaller model trained on CT exists as well. The comparison on equal data concerns MRI and segmentation, and it says nothing about findings in the chest.

**To remember.** Before you train an encoder for CT from the beginning, test a public one for photographs, slice by slice. It is the cheapest baseline, and it shows whether your own training adds anything.

**To remember.** Read the list of the views in a paper as a list of what the encoder was asked to ignore. If mirrored scans or changed grey values are on it, test the side of findings and the detection of fluid separately before you use the encoder for reports.

#### Keeping the features spread out (research level)

DINOv2 adds a term called KoLeo, which pushes each vector away from its nearest neighbour in the batch [Moreno-Aguado et al. 2026, Section 4.2 Pre-training Strategy]. For CT this returns to the problem of §2 in another form. If two patients are both normal, their vectors should be close, and the term separates them. The authors of Curia-2 make this argument [Saporta et al. 2026, Section 2.1 Large-scale Pre-training, ‘Clinical-Prior Regularization’]. In their tests, removing the term raised the same mean score by 1.6 of 100 [Saporta et al. 2026, Section 3.2 Ablation Study]. They replaced it by a term that shapes the distribution of all vectors as a whole towards a normal distribution [Saporta et al. 2026, Section 2.1 Large-scale Pre-training, ‘Clinical-Prior Regularization’] (Balestriero and LeCun 2025), and the score stayed the same [Saporta et al. 2026, Section 3.2 Ablation Study].

**To remember.** A term that spreads all vectors evenly assumes that all images differ. Where most patients are normal, test the training without it.

## 6. Combining objectives

**In short.** Two recent studies trained one encoder on the same scans with different objectives. In both, alignment with reports gave the better recognition of findings. The one that also tested segmentation found masked modelling best for outlines. In a third study, masked modelling had additional scans without reports, and it recognised findings as well as alignment did. In the first two studies, reports were thus an advantage with the same scans, and more scans may make up for them. Published encoders combine the objectives in one training, in stages, or by a simple map between two finished encoders. For a report generator, there is some evidence for reports with a second objective that trains the patch features, but in the held sources we found no study that changed the objective alone and then measured chest reports.

### What was held equal

Most published encoders differ in the objective, the scans, the network, and the amount of computation at once. Their scores cannot show which objective is better. Four studies come closer, because each compares encoders of its own. The table states the main conditions that were the same or different.

|                          | Jolia 2 (Khlaut et al. 2026b)                                                                                                 | JECT (Ko et al. 2026)                                                                                                                                                            | COLIPRI (Wald et al. 2025b)                                                                                                                                                                                                 | ULTRA (Yu et al. 2026)                                                                                                                                                          |
|:-------------------------|:------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Question                 | which objective, alone or mixed                                                                                               | which objective, alone                                                                                                                                                           | alignment with and without a masked objective                                                                                                                                                                               | alignment with and without a stage on images before it                                                                                                                          |
| Start                    | not stated                                                                                                                    | random weights for alignment, and the same encoder and schedule [Ko et al. 2026, S4 Testing the context shortcut, ‘A fixed pixel target’] for MAE and the prediction of features | different: random weights [Wald et al. 2025b, Table 0.B.10] without, and an encoder trained with MAE [Wald et al. 2025b, Table 0.B.12] with the masked objective                                                            | the same model for photographs [Yu et al. 2026, G.3 CT Self-Supervision before Alignment, ‘Self-Supervision versus Direct Alignment’]                                           |
| Scans                    | the same [Khlaut et al. 2026b, Section 1 Introduction], chest and abdomen                                                     | the same [Ko et al. 2026, S5 Ablations, ‘Training’]                                                                                                                              | different: the masked steps also use scans of a screening study [Wald et al. 2025b, Section 4 Experiments], and smaller parts at 1 mm [Wald et al. 2025b, Table 0.B.12]                                                     | the same                                                                                                                                                                        |
| Length and learning rate | 40,000 steps for each objective [Khlaut et al. 2026b, H.1 Setup of the ablation runs], so mixtures take twice as long or more | 50 epochs                                                                                                                                                                        | 125,000 steps [Wald et al. 2025b, Table 0.B.10], which the mixture divides between the two objectives [Wald et al. 2025b, Table 0.B.12]. The learning rate of the mixture is half as high [Wald et al. 2025b, Table 0.B.12] | different: alignment of 100 epochs after the stage, and of 50 without it [Yu et al. 2026, G.3 CT Self-Supervision before Alignment, ‘Self-Supervision versus Direct Alignment’] |
| Test                     | findings and outlines                                                                                                         | findings and the place of nodules                                                                                                                                                | findings, retrieval, outlines, and generated reports                                                                                                                                                                        | retrieval                                                                                                                                                                       |

In all four, the labels for findings were extracted from reports, or the reports themselves were the test. This favours an encoder that was trained on reports. All four studies were also made by the authors of a method that uses reports.

**To remember.** For a comparison of two objectives, write down the start, the scans, the length of the training, and the test of each side. Every entry that differs is a second possible reason for the result.

### Alignment against objectives without reports

Jolia 2 and JECT allow the most direct comparison. In both, the finished encoder was fixed, and the findings were read from it by a linear probe.

| Objective                                                              | Jolia 2: findings, mean AUROC                                                           | Jolia 2: outlines, mean Dice                                                      | JECT: 18 findings, AUROC                                                        | JECT: place of nodules, AUROC |
|:-----------------------------------------------------------------------|:----------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------|:--------------------------------------------------------------------------------|:------------------------------|
| Alignment with reports                                                 | 0.849 [Khlaut et al. 2026b, H.1 Setup of the ablation runs], with one query per concept | 0.618 [Khlaut et al. 2026b, Table 5]                                              | 0.811 [Ko et al. 2026, Table 2]                                                 | 0.775                         |
| Masked voxels (MAE)                                                    | 0.741                                                                                   | best, slightly above 0.645 [Khlaut et al. 2026b, Section 5.1 Pretraining methods] | 0.772 [Ko et al. 2026, S4 Testing the context shortcut, ‘A fixed pixel target’] | not given                     |
| Self-distillation                                                      | lowest [Khlaut et al. 2026b, Section 5.1 Pretraining methods]                           | lowest                                                                            | not tested                                                                      | not tested                    |
| Prediction of features (JEPA)                                          | not in this comparison                                                                  | not in this comparison                                                            | 0.736 [Ko et al. 2026, Table 2]                                                 | 0.682                         |
| Prediction of features and of the report, with outlines of the regions | not tested                                                                              | not tested                                                                        | 0.844 [Ko et al. 2026, Table 2]                                                 | 0.802                         |

On the findings the two studies agree. Alignment was ahead of MAE by 0.11 in one and by 0.04 in the other. On the outlines, which only the first study tested, the order is reversed. §1 to §5 suggest why: reports reward the presence of findings, and masked modelling rewards structure in every patch.

The direction seems reliable for these conditions. In the study on Jolia 2, longer training changed neither result much [Khlaut et al. 2026b, H.1 Setup of the ablation runs]. The authors of JECT trained each setting once and repeated only three, whose probes moved by less than 0.004 [Ko et al. 2026, S3.1 Statistics]. The three are their complete recipe [Ko et al. 2026, S5 Ablations, ‘Second seed’] and two reduced versions of it, one of which is the prediction of features from images alone [Ko et al. 2026, S5 Ablations, ‘Second seed’]. Neither plain alignment nor MAE is among them (Ko et al. 2026). The size of the lead is less certain, for three reasons.

- **The opponent matters.** In the study on Jolia 2, MAE combined with an objective that compares patches between two views reached 0.786 [Khlaut et al. 2026b, H.1 Setup of the ablation runs]. The lead of alignment is then 0.06 and not 0.11.
- **The encoders were not used in the same form.** In the study on Jolia 2, only the aligned encoder had a query for each concept. In JECT, the place of nodules was read from other layers for the aligned encoder [Ko et al. 2026, S5 Ablations, ‘Training’] than for the rest.
- **The studies had another purpose.** The authors of JECT write that their comparisons with alignment and with MAE are not a ranking of the families of objectives [Ko et al. 2026, S1 Scope].

A third study does not show the lead. In the paper on COLIPRI, the probes for findings on CT-RATE reached 0.826 after alignment [Wald et al. 2025b, Table 1] and 0.827 after MAE without any report [Wald et al. 2025b, Table 1]. At a second hospital both had 0.712. Alignment here includes the choice between a sentence and its denial (§2). The network was the same, but the MAE had also seen the screening study [Wald et al. 2025b, Section 4.2 Semantic segmentation], and the length of its training is not stated beside the result. More scans may thus make up for missing reports. This explanation is ours, and no source that we read tests it.

Self-distillation was the weakest in the study on Jolia 2, and in nnFoundation it was also behind MAE (§4). It may need more scans than such studies use. A model trained in this way led the segmentation test of TAP-CT (§5).

**To remember.** Read the size of a lead together with the opponent. Ask whether the strongest variant without reports was tested, and whether it was allowed to use the scans that have no report.

### Comparisons by generated reports

Recognised findings and outlines are not yet reports. Two studies test the use for which this series prepares.

fVLM trained a report generator on fixed encoders from its own abdominal data. The GREEN score, which counts correct and wrong statements in a report, was 0.372 with alignment by organ [Shui et al. 2025, Table 3], 0.334 with plain alignment [Shui et al. 2025, Table 3], and 0.216 with MAE [Shui et al. 2025, Table 3]. However, an encoder that had only been initialised with weights for photographs reached 0.340 [Shui et al. 2025, Table 3]. A fluent report with frequent statements can earn a high score without a good encoder, and Lecture 3.3 treats this problem.

The authors of COLIPRI made such a test for chest CT, with a small language model that writes the findings section [Wald et al. 2025b, Section 4.1 Classification and report generation] from the output of the fixed encoder. A program then read the findings from the generated reports. The macro F1 was 0.408 after alignment, 0.398 when report generation was added as an objective, and 0.441 when masked modelling was added [Wald et al. 2025b, Table 0.D.2]. A second F1 score, called RadFact-CT, which counts correct statements and not findings and mostly concerns normal organs, hardly moved, from 0.667 to 0.670 [Wald et al. 2025b, Table 0.D.2]. The authors suppose that masked modelling suits a language model that reads the patch features [Wald et al. 2025b, Section 5.3 Report generation]. As the first table shows, the encoder with the masked objective also had another start, more scans, finer detail, and a lower learning rate, so the gain cannot be credited to the objective alone.

**To remember.** Judge generated reports by the findings and not only by all correct statements, which mostly concern normal organs. Include a weak encoder as a baseline, to see how much the language model achieves without a good one.

### Mixing in one training

COLIPRI alternates between steps with and without reports [Wald et al. 2025b, Section 3.4 Expanding available data through vision-only self-supervision]. The version with the masked objective was better in every kind of test. The probe for findings rose from 0.826 to 0.862 [Wald et al. 2025b, Table 1], the zero-shot AUROC from 0.763 to 0.805 [Wald et al. 2025b, Table 2], and R@5 from 0.135 to 0.342 [Wald et al. 2025b, Table 4]. The outlines improved as well [Wald et al. 2025b, Section 5.5 Segmentation].

One further run shows, for a single score, how much depended on the start. With zero-shot classification by short sentences, alignment reached 0.7705, the masked objective from random weights 0.7818, and the masked objective after a start from MAE 0.8166 [Wald et al. 2025b, Table 0.D.6]. About three quarters of the gain in this score disappeared without the start . The outlines were then also similar to those after alignment without a masked objective [Wald et al. 2025b, Table 0.D.6]. This rests on a single run and on the score that the authors call the noisiest of their development [Wald et al. 2025b, Appendix 0.B Extended methods and ablations, ‘Field of view and number of patches’]. The values differ from the 0.763 and 0.805 above, which come from the test set and leave out two of the 18 findings. They equal the results on the validation set [Wald et al. 2025b, Table 0.B.7], from which we conclude that they were measured there. Alignment alone after the same start was not tested, so the start and the masked objective cannot be separated completely.

> **Calculation.** Part of the gain that depends on the start: Whole gain: 0.8166 − 0.7705 = 0.0461; Without the start: 0.7818 − 0.7705 = 0.0113; Lost without the start: 0.0348 ÷ 0.0461 = 75%

In the study on Jolia 2, the mixture had the opposite effect on findings: the AUROC fell by 0.04 [Khlaut et al. 2026b, Section 5.1 Pretraining methods] when MAE was added to alignment. The kind of test does not explain the difference, since both studies used probes. The start may explain a part. In earlier tests of their own, the authors of COLIPRI saw slight losses in retrieval and classification from the masked objective [Wald et al. 2025b, Appendix 0.B Extended methods and ablations, ‘Vision-only optimisations’], and the start from MAE reduced them [Wald et al. 2025b, Appendix 0.B Extended methods and ablations, ‘Vision-only optimisations’]. But in the one run without this start, COLIPRI’s score for short sentences did not fall, and no probe is given for this run. The additional scans, which Jolia 2 did not have, and the different networks remain as further reasons. This weighing is ours, and none of the studies that we read tests it.

What did help in Jolia 2 was an objective with content of its own, the organ outlines of §3.

**To remember.** If a mixture begins from a pretrained encoder, ask for two further runs: the mixture without this start, and alignment alone with it. Without both, the gain cannot be divided between the start and the second objective.

### Training in stages

Many encoders are first trained without reports and then aligned. The first stage can use far more scans, because it needs no reports. FlexiCT has three stages: slices, then volumes, then reports [Li et al. 2026a, Abstract]. In a test of the last stage, starting from the full second stage gave an R@5 of 0.378, against 0.318 from random weights [Li et al. 2026a, Section 2.6 Semantic report retrieval bridges imaging and clinical text]. The start after the first stage, on slices alone, gave 0.351.

The authors of ULTRA started from a model for photographs, and for them a stage of self-supervision on CT before the alignment did not help [Yu et al. 2026, Section 5.4 Encoding and Training Design]. R@5 was 0.253 without the stage [Yu et al. 2026, Table S23] and 0.133 with it [Yu et al. 2026, Table S23], although the alignment after the stage was twice as long. The authors conclude that the stage is not necessary for their recipe, and not that such training is useless in general [Yu et al. 2026, G.3 CT Self-Supervision before Alignment, ‘X-ray Co-training’].

The two results do not contradict each other. FlexiCT compared a stage on CT with random weights, and ULTRA compared it with a good model for photographs. Both found random weights to be the worse start. In ULTRA, with all weights of the encoder trained, the change from the model for photographs to random weights reduced R@10 from 0.575 [Yu et al. 2026, Table 6] to 0.206 [Yu et al. 2026, Table 6].

The values of R@5 in this section may be compared only within a study. The test sets, the treatment of equal reports, and the direction of the search differ. The final COLIPRI model, for example, has 0.351 in its own paper, whereas COLIPRI has 0.219 for the search of reports and 0.287 for the search of scans [Ko et al. 2026, Table S14] in the test by the authors of JECT (Wald et al. 2025b). Lecture 1.3 compares the tests of four teams. They differ by more than a factor of two, and the papers do not show why.

**To remember.** Test an additional stage against the best start that you already have, for example a public model for photographs. A gain over random weights does not show that the stage is worth its computation.

### Joining two finished encoders

The most economical combination trains neither encoder. LightAlign takes a fixed image encoder trained by self-distillation and a fixed text encoder, and calculates a linear map between their vectors from a small number of pairs (Sun et al. 2026). A classifier for each finding, trained on reports, is then applied to the mapped scan. With 200 pairs this reached an AUROC of 0.754 on CT-RATE [Sun et al. 2026, Section 4.5 Results with a few hundred pairs], above the published 0.733 of CT-CLIP, and with all 5,994 pairs 0.824, against 0.816 for COLIPRI [Sun et al. 2026, Section 4.5 Results with a few hundred pairs]. The kind of test is not the same, because the values of CT-CLIP and COLIPRI come from tests with sentences. With sentences, LightAlign reached 0.734 with 1,600 pairs [Sun et al. 2026, Table 3]. The classifier does not favour every model, however: with it, CT-CLIP fell to 0.682 [Sun et al. 2026, Section 4.5 Results with a few hundred pairs].

The study contains a control that shows where this success comes from. If a simple classifier is trained directly on the image vectors of the same scans, without any text encoder, it reaches 0.698, 0.767, and 0.806 with 100, 400, and 1,600 scans, and LightAlign 0.727, 0.782, and 0.809 [Sun et al. 2026, Table 3]. The advantage of the map shrinks from 0.029 to 0.003 [Sun et al. 2026, Table 3]. The information on the findings was already present in the features of the image encoder. The choice of the image encoder explained 99% of the differences between the settings, and that of the text encoder 0.7% [Sun et al. 2026, Section 4.4 Number of pairs and encoder choice].

This qualifies §1. Alignment with reports is one way to make findings accessible, and a good encoder without reports together with a few hundred labels is another. The two differ in what they allow afterwards, since a classifier answers only the questions for which it was trained.

**To remember.** When you join two finished encoders, compare several image encoders before you try other text encoders. In the one study described here, the choice of the image encoder explained nearly all of the differences.

### A choice for a given use

The table combines the results. Its recommendations are our conclusions from few studies, and each should be tested on the intended data.

| Use                                  | Start with                                                                    | Reason                                                                                              | What remains open                                                                                       |
|:-------------------------------------|:------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------|
| Recognise listed findings            | any strong encoder and a classifier on labels from reports                    | a simple classifier came close to a linear map to a text encoder (this section)                     | findings that are not on the list                                                                       |
| Search for scans or reports by text  | alignment, with corrected targets                                             | retrieval needs both encoders                                                                       | equal reports count as errors in the test as well                                                       |
| Outline organs or lesions            | masked modelling, or nnU-Net without pretraining                              | best Dice in one comparison with alignment (this section), and few models exceed nnU-Net (§4)       | small data sets                                                                                         |
| Read by a language model for reports | alignment by organ or sentence, with a second objective on the patch features | findings from the reports, and place from the patches (§3), and better generated reports in COLIPRI | the one test on chest reports that we found changed the start and the scans together with the objective |
| Side and small nodules               | additional supervision for the side or the position                           | neither alignment with whole reports nor an objective on images rewards them (§1, §4, and §5)       | whether the language model uses the information (see Lecture 2.3)                                       |

**A decision for the constructed scan.** A report generator shall state all four findings. The two effusions and the calcification occur in many reports and are named with their organ, so alignment by organ gives them a clear reward. The side of the pleural effusion needs separate regions for the two lungs and no random mirroring without an exchange of the words. The nodule of 6 mm has a reward only in the lung sentences, over a region of about 1,221 tokens. For it, marked positions or a separate test would be the first investment.

**To remember.** List the findings that your reports must state, and mark for each which part of the training rewards it. A finding without a mark needs its own supervision or its own test.

Published encoders and their training, for looking up

“Not stated” means that we did not find the value in the full text. The table was compiled in December 2026.

| Encoder                                | Objectives                                                                                                                                         | Data                                                                                                                                   | Batch                                                                                                                                                                                                                                                                                       | Computation                                                                                                                                                                          |
|:---------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| CT-CLIP (Hamamci et al. 2024b)         | alignment                                                                                                                                          | CT-RATE                                                                                                                                | not stated                                                                                                                                                                                                                                                                                  | four A100 [Hamamci et al. 2024b, Computational hardware and software], 72 hours [Yu et al. 2026, Table S7] according to the paper on ULTRA                                           |
| Merlin model (Blankemeier et al. 2024) | alignment and diagnosis codes                                                                                                                      | 15,331 abdominal CT                                                                                                                    | 18                                                                                                                                                                                                                                                                                          | one A6000                                                                                                                                                                            |
| COLIPRI (Wald et al. 2025b)            | alignment, denied sentences, report generation, masked voxels                                                                                      | CT-RATE and scans of a screening study                                                                                                 | 8 or 16                                                                                                                                                                                                                                                                                     | four A100                                                                                                                                                                            |
| HLIP (Zhao et al. 2025a)               | alignment                                                                                                                                          | CT-RATE, and separate models for the head                                                                                              | 512                                                                                                                                                                                                                                                                                         | four A40, below 6 hours [Zhao et al. 2025a, Section 4.3 Chest CT]                                                                                                                    |
| Pillar-0 (Agrawal et al. 2025b)        | classification of photographs, then alignment for each kind of examination separately [Agrawal et al. 2025b, A.0 Pillar-0, ‘Pretraining pipeline’] | 155,292 CT and MRI examinations                                                                                                        | up to 256                                                                                                                                                                                                                                                                                   | eight H100, hours not stated                                                                                                                                                         |
| fVLM (Shui et al. 2025)                | alignment by organ                                                                                                                                 | 69,086 patients, abdomen, or CT-RATE                                                                                                   | 48                                                                                                                                                                                                                                                                                          | four A100                                                                                                                                                                            |
| ConQuer (Khlaut et al. 2026a)          | alignment by concept                                                                                                                               | 74,434 pairs, chest and abdomen [Khlaut et al. 2026a, Section 4.1 Experimental Setup]                                                  | 48 [Khlaut et al. 2026a, Appendix D Training Hyperparameters]                                                                                                                                                                                                                               | eight H100, 120,000 steps [Khlaut et al. 2026a, Appendix D Training Hyperparameters]                                                                                                 |
| ORGANIC-3D (Liu et al. 2026b)          | alignment by organ, erased organs, mirrored scans                                                                                                  | CT-RATE and Merlin                                                                                                                     | 16                                                                                                                                                                                                                                                                                          | four H100 with four scans each, 22 hours [Liu et al. 2026b, Section 4.2 Implementation details and baselines, ‘Training’]                                                            |
| SPECTRE (Claessens et al. 2025)        | self-distillation, then alignment                                                                                                                  | public CT                                                                                                                              | 1,536, then 144 [Claessens et al. 2025, Table 5]                                                                                                                                                                                                                                            | 24 B200 [Claessens et al. 2025, B.2 Hardware], hours not stated                                                                                                                      |
| FlexiCT (Li et al. 2026a)              | self-distillation in 2D and 3D, then alignment                                                                                                     | 266,227 public CT, 63,710 with reports                                                                                                 | 1,600 [Li et al. 2026a, Section 4.2 Phase 1: 2D anatomical pretraining] in the first stage                                                                                                                                                                                                  | 16 B200                                                                                                                                                                              |
| nnFoundation (Harsy et al. 2026)       | masked voxels                                                                                                                                      | 2.1 million CT, MRI, and PET [Harsy et al. 2026, Large-scale multimodal 3D radiological data enables general-purpose pretraining]      | 96 [Harsy et al. 2026, Section 4.3 Model training and scaling]                                                                                                                                                                                                                              | 400 hours on an A100 for each objective in the comparison [Harsy et al. 2026, Section 4.2 Controlled benchmarking motivates a complementary model set] on about 630,000 volumes (§4) |
| Curia (Dancette et al. 2025)           | self-distillation on slices                                                                                                                        | 200 million CT and MRI slices                                                                                                          | 512 or 256 slices, for the smaller and the larger model [Dancette et al. 2025, Table 1]                                                                                                                                                                                                     | 16 A100, 125 hours for the smaller model [Dancette et al. 2025, Section 4.6 Computing software and hardware]                                                                         |
| CARE (Zhuang et al. 2026)              | three stages, up to alignment by region                                                                                                            | 965,974 volumes, 674,372 of them with reports [Zhuang et al. 2026, Section 4.2 Study data and cohorts, ‘Large-scale pretraining data’] | 720 [Zhuang et al. 2026, Section 4.3 Model development, ‘Pretraining implementation’], 512 [Zhuang et al. 2026, Section 4.3 Model development, ‘Pretraining implementation’], and 900 [Zhuang et al. 2026, Section 4.3 Model development, ‘Pretraining implementation’] in the three stages | three or four H800, 504, 672, and 504 GPU hours [Zhuang et al. 2026, Section 4.3 Model development, ‘Pretraining implementation’]                                                    |

CARE shows the present scale of such recipes. In its authors’ tests of the classification of abnormalities of the head, the chest, and the abdomen, it was 0.088 in AUROC ahead of the second model, the abdominal Merlin model [Zhuang et al. 2026, Section 2.1 Volume-level recognition, ‘Abnormality classification under full fine-tuning…]. For these tests, all encoders were trained further on each task [Zhuang et al. 2026, Table 8]. On the chest alone, it had 0.909 against 0.819 for the strongest other model [Zhuang et al. 2026, Section 2.1 Volume-level recognition, ‘Abnormality classification under full fine-tuning…]. It was also examined in a prospective study, which was observational [Zhuang et al. 2026, Section 3 Discussion]. Because it differs from the others in data, size, and training, the result does not show which of its parts matters.

**To remember.** Use this table to judge whether you can repeat a recipe. A batch size without the number of scans, or a graphics card without the hours, is not enough to reproduce a result.

**To remember.** For a report generator, a reasonable first choice is an encoder trained on reports by organ or by sentence and with a second objective on the patches. In the held sources we found no study that isolates the effect of the objective on chest reports, so compare at least two encoders on your own reports. Before you pretrain one of your own, train a simple classifier on a public encoder. If it already recognises the findings you need from the patch features, including their side and the small nodules, the money is better spent on the reports and the tests.

#### How many pairs a linear map needs (research level)

LightAlign also gives a rule for the number of pairs. Suppose that both sides are reduced to $k$ dimensions, and that one direction of the image features and one of the text features have a squared correlation $\rho$. The direction can be found only if the number of pairs exceeds a threshold [Sun et al. 2026, Section 1 Introduction]

$$
n^{*} = k \left(1 + \frac{1}{\rho}\right) .
$$

With $k = 64$, a strong direction with $\rho = 0.5$ requires 192 pairs, and a weak one with $\rho = 0.05$ requires 1,344 . Common and conspicuous findings are thus aligned first. The authors tested the rule on their features and found a small error for the three strongest directions [Sun et al. 2026, Section 4.4 Number of pairs and encoder choice]. The values of 0.5 and 0.05 are chosen by us.

> **Calculation.** Pairs needed for one direction: ρ = 0.5: 64 × (1 + 2) = 192; ρ = 0.05: 64 × (1 + 20) = 1,344

**To remember.** With few pairs, only the strongest relations between image and text can be found. Test rare and faint findings separately before you trust a map from a few hundred pairs.

## 7. Summary

- **Alignment with reports.** The encoder learns to choose the right report from a batch. It learns the features that distinguish these reports, and a single conspicuous finding can be enough. What the reports omit is not rewarded (§1).
- **Equal reports.** If $m$ of $B$ reports say the same, the loss cannot fall below $(m/B) \log m$ by representing the findings. With three normal reports among eight, the limit is 0.41. A lower loss shows that the encoder uses something that the reports do not state (§2).
- **Large batches.** The number of false negatives in a batch grows with the square of its size, and the number for each scan in proportion to it. On chest radiographs, training with a batch of 1,024 failed. In two experiments on CT, dividing reports into sentences or single findings brought the larger part of the gain (§2).
- **Alignment by organ.** A single token has a weight of 0.007% in the mean of the scan and of 0.08% in the mean of the lungs. Comparing by organ reduces the dilution, but it makes equal texts more frequent. A learned query does not reliably look at its organ unless it is trained to do so (§3).
- **Masked modelling.** The encoder restores hidden patches. No report is needed, and small parts at fine resolution suffice. Small abnormalities have almost no influence on the error (§4).
- **Self-distillation.** The encoder reproduces the answer of its own running mean. Two opposite corrections prevent collapse. The choice of the views decides what the encoder is asked to ignore (§5).
- **Comparison.** In two studies with one encoder and the same scans, alignment with reports gave better recognition of findings than the objectives without reports that were tried. The one that tested outlines found masked modelling best. In a third study, masked modelling had additional scans and equalled alignment in the findings (§6).
- **Combination.** A masked objective in addition to alignment raised the scores for findings in one study and lowered them in another. In one zero-shot test of the first, about three quarters of the gain disappeared without a start from an encoder trained with MAE. The one test with generated chest reports also favoured the masked objective, but it changed the start and the scans as well. A simple classifier on a good encoder came close to an alignment with 1,600 pairs (§6).

**To remember.** Judge an encoder by three questions: which texts counted as wrong during its training, which views counted as equal, and which output was tested.

## 8. Open questions

1.  **Does the better encoder give the better report?** The comparisons of §6 measure findings and outlines on the fixed encoder. Two sources go further and test generated reports, fVLM with abdominal data and COLIPRI with chest CT. In COLIPRI the encoder with the masked objective gave the better reports, but its start and its scans were different as well. No source that we read changes only the objective and then measures the correctness of chest reports.
2.  **When does a second objective help the findings?** Masked modelling raised the scores in COLIPRI and lowered them in the study on Jolia 2. An experiment that varies the start, the additional scans, and the resolution separately would show the reason.
3.  **How large may a batch be for chest CT?** The failure at large batches was measured on radiographs. The number of equal and overlapping reports in CT-RATE is known in part (§2), so the point at which larger batches become harmful could be predicted and tested.
4.  **Which differences between texts must count?** Treating “left” and “right” or “4 mm” and “6 mm” as equal reduces false negatives and removes information that a report needs. For the size we found no test of the remedies in §2 in the held sources. For the side, STAT reports a gain, but from an additional target for the location and not from the unit of text alone [Durugöl et al. 2026, Section 4.2 What makes STAT work].
5.  **What can earlier scans contribute?** A patient with several examinations provides natural pairs in which one finding has changed and the anatomy has not. Such pairs would reward small differences directly. The methods of this lecture treat every examination by itself.
6.  **Do the results hold beyond one hospital?** Most chest models were trained on CT-RATE, whose reports share one style and one translation program. Lecture 1.3 describes the external test sets.

**To remember.** If your archive contains patients with several examinations, keep the link between their scans. Such pairs show a change in a finding against the same anatomy, and the methods of this lecture do not use them.

## 9. Check yourself

**Explain**

1.  An encoder has been trained by alignment with reports. The report of a scan mentions a large effusion and a nodule of 5 mm. Why can the training error for this scan be nearly zero although the encoder does not represent the nodule?
2.  The report is given to a network as an aid while it predicts hidden regions of a scan. Why does this improve the prediction but hardly the encoder?
3.  A colleague says: “Our encoder was trained with random mirroring and still finds effusions with an AUROC of 0.90. The mirroring did no harm.” What does the score show, and what does it not show?

**Estimate**

4.  A batch of 16 contains four normal examinations with word-for-word equal reports and twelve different ones. What is the lower limit of the loss? What is the loss of guessing?

5.  The batch of question 4 is enlarged to 64 with the same share of normal examinations. How does the limit change? How does the limit relate to the loss of guessing in both cases?

6.  An encoder works with patches of 16 mm. An adrenal gland has a volume of about 4 ml, a value chosen for the question. What weight has a single token in the mean over the gland, and what weight in the mean over a scan with 13,824 tokens? What does the first number imply about the choice of the patch?

7.  (Research) A scan has $m = 10$ correct reports in a batch of $B = 100$. What share of the squared gradient at the start of the training is useful? What share remains if the batch grows to 1,000 and contains 100 correct reports?

**Diagnose**

8.  You double the batch from 128 to 256. The training loss falls as before, but the AUROC on held-out scans reaches its maximum earlier and then declines. Name a likely cause and a test for it.
9.  During self-distillation, the entropy of the teacher’s output for single images is near zero and so is the entropy of the mean over many images. What has happened? Which two settings do you check?
10. An encoder with organ queries classifies heart findings well. The attention of its heart query lies mostly on the lungs. Is this an error? What could go wrong later?

**Decide**

11. A hospital has 200,000 chest CT scans without usable reports and 3,000 scans with reports. It wants to detect 15 listed findings. Which training do you propose, and what do you try first?
12. A report generator shall name the side of every effusion and state nodules from 6 mm. You may choose between a public encoder aligned with whole reports and one aligned by organ with outlines used in training. Which do you choose, and what do you test before you attach the language model?

Answers

1.  The loss asks only which report in the batch belongs to the scan. The effusion distinguishes the report from the others, unless another one mentions the same kind of effusion. The nodule then adds nothing to the choice and receives no reward (§1).
2.  The text supplies the hidden finding. The network can copy it from the text, and the error no longer depends on what the encoder has extracted from the image. The report helps the encoder if it is the target (§5).
3.  It shows that the presence of an effusion is recognised. The AUROC for presence does not ask for the side. Mirrored views that count as equal give the encoder no reason to represent the side. Whether it has lost the side is not known from this argument, so a test with two sentences that differ only in the side is needed (§3, §5).
4.  (4 ÷ 16) × ln 4 = 0.35. Guessing gives ln 16 = 2.77 (§2).
5.  There are now 16 equal reports among 64, and (16 ÷ 64) × ln 16 = 0.69. Guessing gives ln 64 = 4.16. The limit has doubled, while the loss of guessing has grown by half. The share of the loss that no knowledge of findings can remove rises from one eighth to one sixth (§2).
6.  One token has 4.096 ml, about the volume of the gland. If the gland lay exactly in one token, the weight would be near 100%. In the mean over the scan it is 0.007%. In practice the gland crosses the borders of the grid and lies in several tokens that also contain neighbouring tissue. Alignment by organ removes the dilution, but it cannot separate the gland from its surroundings inside a token. Smaller patches would (§3, and Lecture 1.1 §7).
7.  (100 − 10) ÷ (10 × 99) = 9.1%. In the larger batch, (1,000 − 100) ÷ (100 × 999) = 0.9%. The proportion of correct reports is the same, and the useful share has fallen to a tenth (§2).
8.  False negatives are a likely cause, since their number grows with the square of the batch. Count equal and nearly equal reports in the batches, and calculate the limit. Then repeat the training with a target that treats equal reports as correct. If the decline disappears, this supports the explanation. A supervised classifier on the same scans shows whether ordinary overfitting is the reason (§2).
9.  All images receive the same answer, one prototype for all. This is the collapse that centring prevents. Check whether the centre is updated and subtracted, and whether the temperature of the teacher is too low. Crops that contain only air can contribute as well (§5).
10. It need not be an error for the classification, since signs outside the heart can be related to heart disease, such as fluid beside the lungs. But the score then rests on such signs. It can fail in patients without them, and a language model that receives this query as “the heart” receives information on the lungs. A test that erases the organ shows how much the score depends on it (§3, and Lecture 2.3).
11. First train a simple classifier on the features of public encoders with labels from a part of the 3,000 reports, which costs little, and keep the other patients for the test. If this is not sufficient, train an encoder further on the 200,000 scans with an objective that needs no report, for example masked modelling, and repeat the test. In COLIPRI’s comparison, masked modelling with additional scans recognised findings as well as alignment did. Alignment with 3,000 pairs alone is unlikely to be the best use, because the list of findings is fixed and a classifier answers it directly (§4, §6).
12. The one aligned by organ, if left and right lung are separate regions. The evidence is one ablation, in which queries for the organs, with left and right apart, raised the accuracy for the side from 53% to 69% on CT-RATE. Before attaching the language model, test the side with pairs of sentences, and the nodules with a classifier on the patch features, by size. If the patch features do not show nodules of 6 mm, no language model can report them reliably (§3, §6).

## 10. Limits of the evidence

The arguments of §1 to §5 on what an objective rewards follow from the formulas, and the reader can check them. They show what need not be learned, not what is absent from a trained encoder. An encoder can represent more than its objective demands.

- **The batch is constructed.** Its similarities are chosen, and three of eight reports are equal. In CT-RATE, equal reports are far rarer and overlapping ones the rule. The limit of 0.41 illustrates a mechanism and is not an estimate for real training.
- **Authors test their own methods.** Every comparison in the table below was made by the authors of one of the methods. Most are preprints, and most settings were trained once. §6 lists what was held equal in the four studies on which its conclusions rest.
- **The failure at large batches was not shown for chest CT.** The experiments used chest radiographs, artificial images, and one abdominal CT data set.
- **Findings are labels from reports.** A program extracts them from the same kind of text on which the aligned encoders were trained. This favours alignment, and an abnormality that no report mentions counts as absent for all.
- **What is not covered.** The lecture does not treat training on CT together with other kinds of images, or the licences of data and weights.

**To remember.** Check where the labels of a test come from. If a program took them from reports, the test favours encoders that were trained on the same kind of text.

Table of evidence

| Result                                                                                                         | Source                             | Kind of evidence                                                                                           | Cases and validation                                                                                                          |
|:---------------------------------------------------------------------------------------------------------------|:-----------------------------------|:-----------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------|
| Score falls while the loss falls, and a batch of 1,024 fails                                                   | (Gao et al. 2026)                  | preprint, authors’ experiments                                                                             | chest radiographs of MIMIC-CXR, and abdominal CT for the first part                                                           |
| AUROC with sentences +0.079, with a corrected target +0.035                                                    | (Gao et al. 2026)                  | the same                                                                                                   | abdominal CT, internal, with confidence intervals                                                                             |
| Number of equal reports in CT-RATE                                                                             | (Yu et al. 2026)                   | count and simulation                                                                                       | 24,128 scans, 47,149 volumes                                                                                                  |
| Correction for equal reports AUROC +0.025, +0.016 at an external hospital                                      | (Yu et al. 2026)                   | preprint, own method, single runs                                                                          | 1,564 scans of CT-RATE, external on RAD-ChestCT with 3,630 scans [Yu et al. 2026, A.2 Evaluation Data]                        |
| Text unit: 0.615, 0.807, 0.852, 0.877                                                                          | (Durugöl et al. 2026)              | preprint, own method, fixed encoders                                                                       | 3,039 volumes of CT-RATE, external on RAD-ChestCT, best of three query forms chosen on the test set                           |
| Alignment by organ 0.813 against 0.684, and 0.778 against 0.704                                                | (Shui et al. 2025)                 | own method                                                                                                 | own abdominal data, 3,459 patients [Shui et al. 2025, Section 4.1 Experimental Setup], and CT-RATE with 16 of the 18 findings |
| Accuracy for the side, five steps                                                                              | (Liu et al. 2026b)                 | preprint, own benchmark and model                                                                          | CT-RATE and Merlin data, chance 50%                                                                                           |
| Reports against images only, one encoder                                                                       | (Khlaut et al. 2026b)              | preprint, own method, 15 configurations                                                                    | four test sets for findings, two of them external, and 13 for segmentation                                                    |
| Reports against images only, one encoder                                                                       | (Ko et al. 2026)                   | preprint, own method, one run for each setting, only the complete recipe and two reduced versions repeated | 1,544 scans of CT-RATE for the findings                                                                                       |
| MAE ahead of self-distillation and image contrast, but last at classification with a convolutional network     | (Harsy et al. 2026)                | development comparison by one project                                                                      | nine tasks, only two of them classification                                                                                   |
| Masked objective added: R@5 0.135 to 0.342                                                                     | (Wald et al. 2025b)                | preprint, own method, start and scans changed as well                                                      | 1,493 reports of CT-RATE                                                                                                      |
| Masked objective added: macro F1 of generated reports 0.408 to 0.441                                           | (Wald et al. 2025b)                | the same                                                                                                   | generated reports for CT-RATE, small language model                                                                           |
| MAE alone equal to alignment (with the choice between a sentence and its denial) in the probe, 0.827 and 0.826 | (Wald et al. 2025b)                | the same, MAE with additional scans                                                                        | CT-RATE, and equal on RAD-ChestCT as well                                                                                     |
| Stage of self-supervision helps, or does not                                                                   | (Li et al. 2026a) (Yu et al. 2026) | own methods, single runs                                                                                   | CT-RATE, different recipes and starts, in ULTRA also a different length of the alignment                                      |
| Linear map with 200 pairs 0.754                                                                                | (Sun et al. 2026)                  | preprint, own method, five repetitions                                                                     | 3,002 scans of CT-RATE, external on RAD-ChestCT                                                                               |

**To remember.** The strongest evidence is a change of one part within one study. Rely on such differences, and treat rankings across papers as suggestions for your own test.

## Further reading

- Radford et al. (2021): CLIP, the origin of the loss in §1, with a detailed account of its training (Radford et al. 2021).
- Gao et al. (2026): CorLIP, the theory of equal reports and the limit of the loss, clearly derived (Gao et al. 2026).
- Yu et al. (2026): ULTRA, with counts of equal reports in CT-RATE and a large number of ablations (Yu et al. 2026).
- Shui et al. (2025): fVLM, the standard reference for alignment by organ in CT (Shui et al. 2025).
- Khlaut et al. (2026): Jolia 2, the broadest comparison of objectives on one encoder that we found (Khlaut et al. 2026b).
- Ko et al. (2026): JECT, on why a hidden finding teaches an encoder nothing (Ko et al. 2026).
- Harsy et al. (2026): nnFoundation, on masked modelling at large scale and on the strength of nnU-Net (Harsy et al. 2026).
- Caron et al. (2021): DINO, for self-distillation and collapse (Caron et al. 2021).

## References

- Agrawal et al. 2025b. Pillar-0: A New Frontier for Radiology Foundation Models. https://arxiv.org/abs/2511.17803
- Anirudh and Thiagarajan 2026. VoxForge: A Unified Foundation Model for Dense 3D Features Across MRI, CT and PET. https://arxiv.org/abs/2611.25309
- Assran et al. 2023. Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. https://arxiv.org/abs/2301.08243
- Balestriero and LeCun 2025. LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics. https://arxiv.org/abs/2511.08544
- Blankemeier et al. 2024. Merlin: A Computed Tomography Vision-Language Foundation Model and Dataset. https://arxiv.org/abs/2406.06512
- Caron et al. 2021. Emerging Properties in Self-Supervised Vision Transformers. https://arxiv.org/abs/2104.14294
- Chen et al. 2020. A Simple Framework for Contrastive Learning of Visual Representations. https://arxiv.org/abs/2002.05709
- Claessens et al. 2025. Scaling Self-Supervised and Cross-Modal Pretraining for Volumetric CT Transformers. https://arxiv.org/abs/2511.17209
- Dancette et al. 2025. Curia: A Multi-Modal Foundation Model for Radiology. https://arxiv.org/abs/2509.06830
- Durugöl et al. 2026. Clinical Reports Are Not Image Captions. https://arxiv.org/abs/2611.36039
- ECT-CLIP (EMNLP 2026). ECT-CLIP: Resource-Efficient CT Vision-Language Pretraining via Negative Scaling. https://aclanthology.org/2026.emnlp-main.991.pdf
- Gao et al. 2026. Rethinking Contrastive Targets in Radiology Language-Image Pretraining. https://arxiv.org/abs/2611.24016
- Hamamci et al. 2024b. Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography. https://arxiv.org/abs/2403.17834
- Harsy et al. 2026. nnFoundation: 3D Foundation Models for Radiology. https://arxiv.org/abs/2609.26924
- He et al. 2021. Masked Autoencoders Are Scalable Vision Learners. https://arxiv.org/abs/2111.06377
- Khlaut et al. 2026a. Jolia: Concept-Level Vision-Language Alignment for 3D CT Contrastive Learning. https://arxiv.org/abs/2606.24570
- Khlaut et al. 2026b. Jolia 2: Reconciling Vision-Language Alignment and Dense Visual Learning for 3D CT Foundation Models. https://arxiv.org/abs/2611.38128
- Ko et al. 2026. JECT: Addressing the Context Shortcut in Joint-Embedding Predictive Learning for Chest CT. https://arxiv.org/abs/2611.31849
- Li et al. 2022a. Scaling Language-Image Pre-training via Masking. https://arxiv.org/abs/2212.00794
- Li et al. 2025a. How Well Do Supervised 3D Models Transfer to Medical Imaging Tasks?. https://arxiv.org/abs/2501.11253
- Li et al. 2026a. Universal CT Representations from Anatomy to Disease Phenotype through Agglomerative Pretraining. https://arxiv.org/abs/2605.21906
- Lin et al. 2024a. CT-GLIP: 3D Grounded Language-Image Pretraining with CT Scans and Radiology Reports for Full-Body Scenarios. https://arxiv.org/abs/2404.15272
- Liu et al. 2026b. ORGANIC3D: Grounding 3D CT Vision Language Models in Organ Level Image Text Coupling. https://arxiv.org/abs/2611.23529
- Moreno-Aguado et al. 2026. Learning Robust Visual Features in Computed Tomography Enables Efficient Transfer Learning for Clinical Tasks. https://arxiv.org/abs/2604.04133
- Oord et al. 2018. Representation Learning with Contrastive Predictive Coding. https://arxiv.org/abs/1807.03748
- Oquab et al. 2023. DINOv2: Learning Robust Visual Features without Supervision. https://arxiv.org/abs/2304.07193
- Pai et al. 2025. Vision Foundation Models for Computed Tomography. https://arxiv.org/abs/2501.09001
- Radford et al. 2021. Learning Transferable Visual Models From Natural Language Supervision. https://arxiv.org/abs/2103.00020
- Saporta et al. 2026. Curia-2: Scaling Self-Supervised Learning for Radiology Foundation Models. https://arxiv.org/abs/2604.01987
- Shui et al. 2025. Large-scale and Fine-grained Vision-language Pre-training for Enhanced CT Image Understanding. https://arxiv.org/abs/2501.14548
- Siméoni et al. 2025. DINOv3. https://arxiv.org/abs/2508.10104
- Sun et al. 2026. What Matters for Cross-Modal Alignment. https://arxiv.org/abs/2611.20000
- Vaish et al. 2026. Manekko: Training Small but Foundational 3D Medical Models by Mimicking Natural Vision Model Features. https://arxiv.org/abs/2611.37538
- Veenboer et al. 2025. TAP-CT: 3D Task-Agnostic Pretraining of Computed Tomography Foundation Models. https://arxiv.org/abs/2512.00872
- Wald et al. 2025a. Primus: Enforcing Attention Usage for 3D Medical Image Segmentation. https://arxiv.org/abs/2503.01835
- Wald et al. 2025b. Comprehensive language-image pre-training for 3D medical image understanding. https://arxiv.org/abs/2510.15042
- Wang and Liu 2020. Understanding the Behaviour of Contrastive Loss. https://arxiv.org/abs/2012.09740
- Wang et al. 2026a. Enhancing Fine-Grained Spatial Grounding in 3D CT Report Generation via Discriminative Guidance. https://arxiv.org/abs/2604.10437
- Wasserthal et al. 2022. TotalSegmentator: robust segmentation of 104 anatomical structures in CT images. https://arxiv.org/abs/2208.05868
- Wu et al. 2024a. VoCo: A Simple-yet-Effective Volume Contrastive Learning Framework for 3D Medical Image Analysis. https://arxiv.org/abs/2402.17300
- You and Chu 2026. Fine-Grained Vision-Language Pretraining with Organ-Conditioned Pattern Tokens for CT Understanding. https://arxiv.org/abs/2607.13892
- Yu et al. 2026. ULTRA: A Unified Lifted Transformer for 3D CT Vision-Language Pretraining with 2D X-rays. https://arxiv.org/abs/2612.00288
- Zhai et al. 2023a. Sigmoid Loss for Language Image Pre-Training. https://arxiv.org/abs/2303.15343
- Zhang et al. 2020. Contrastive Learning of Medical Visual Representations from Paired Images and Text. https://arxiv.org/abs/2010.00747
- Zhao et al. 2025a. Towards Scalable Language-Image Pre-training for 3D Medical Imaging. https://arxiv.org/abs/2505.21862
- Zhou et al. 2021. iBOT: Image BERT Pre-Training with Online Tokenizer. https://arxiv.org/abs/2111.07832
- Zhuang et al. 2026. A generalizable vision-language CT foundation model for real-world clinical utility. https://arxiv.org/abs/2612.02207
