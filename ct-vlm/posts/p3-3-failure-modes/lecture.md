# Errors in Generated CT Reports

Source: https://xserban.github.io/folia/ct-vlm/posts/p3-3-failure-modes/ · Version 0.29 (2026-12-28) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Liang et al. 2026d, Section 3.2 The gap along the pipeline], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture asks why a model leaves findings out of a report that can be read from its own internal states, which other errors generated reports contain, and what the tested remedies cost in false findings. The lecture assumes Lecture 1.3 on the scores. Most results come from studies of the year 2026.*

## Introduction

A radiologist opens the draft of a report that a model has written for a chest CT. The draft is fluent, uses the usual order of the organs, and states that the heart is of normal size and that no fluid was seen around it. Nothing in the text shows that the scan does contain such fluid. An error in a draft of this kind is found only by reading the scan again, which is the work that the draft was meant to shorten.

One would expect that a missing finding was lost in the image part of the model, because it was too small or because the visual tokens did not carry it. The earlier lectures treat this case. In several systems, however, the information was still there. In the study of SelfCue, a small additional network read the internal states of a language model and ranked the scans by the probability of each finding. Its mean AUROC over 18 findings was 0.848, and that of the finished reports 0.739 [Liang et al. 2026d, Section 3.2 The gap along the pipeline]. A part of what could be read from the model did not reach the page.

This lecture asks why that happens, which other errors generated reports contain, and which remedies have been tested. It also asks what each remedy costs, because a model that is made to write more findings may also write findings that the patient does not have.

**Running example.** The constructed scan of the series shows a nodule of 6 mm in the right lower lobe, a small effusion on the left, calcified coronary arteries, and some fluid around the heart. The nodule matters because a few such nodules are early cancers, the effusion because its side decides where it is drained, the calcium because it is a sign of diseased arteries, and the fluid around the heart because a large amount can hinder its beat (see Lecture 1.1). CT-CHAT, the first system of this series, wrote one and the same report for more than a quarter of the scans of a test. It contains the sentence “Pericardial effusion-thickening was not observed.” [Maye-Lasserre et al. 2026, Table in A.5 Additional Quantitative Analysis on Template Collapse, ‘A.5.1 Dominant Templ…]. Only the beginning of the text is printed. For our scan, this normal report would miss all four findings, and it would deny at least the fluid around the heart. Whether CT-CHAT would write it for this scan is unknown, since the scan does not exist.

**Outline.** The background describes how a report is written word by word, and how its findings are read and counted. §1 distinguishes five kinds of error and the measures that count them. §2 treats the most conspicuous pattern, one normal report for many patients. §3 contains the main calculation: it predicts from two bell curves and one threshold how often a common and a rare finding are written. §4 explains which measurements can test this prediction and gives their results. §5 turns to denied findings, wrong sides, and false certainty, which the usual scores do not count. §6 compares the remedies and the false findings that come with them.

**To remember.** A fluent report does not show what it leaves out. Judge a model by the findings that its reports miss or invent, and not by their style.

## Background

**In short.** A model writes a report word by word and learns to do so from reports that consist mostly of normal statements. A program then reads the finished report and notes which of 18 findings it states. It treats a finding that is not mentioned as absent. A small network that reads the internal states of the model shows how well these states separate the patients. The difference between its AUROC and that of the report is called the surfacing gap.

### Writing word by word

A language model writes a report as a sequence of tokens. At each step it assigns a probability to every entry of its vocabulary, chooses one, and continues from there. With greedy decoding it always takes the most probable entry. Several systems of this lecture write in this way or nearly so. SelfCue chooses greedily [Liang et al. 2026d, Section 4.1 Self-cued decoding]. A finding therefore appears in the report only if, at some step, the beginning of its sentence is more probable than every other continuation.

The model learns these probabilities by predicting the next word of real reports. Real reports name many organs, most of which are normal. In one collection of reports for CT-RATE, whose sentences were divided into statements by a program, a report contained on average 6.0 positive and 14.8 negative statements [Li et al. 2026b, Table 4], so that 71% were negative . Lecture 4.1 (background) gives a different quantity, the share of the text and not of the statements. One group estimates that about 90% of the tokens in reports describe normal anatomy [Bumgardner et al. 2026, III-C Four-Phase Curriculum Learning, ‘III-C 3 Phase 3: Generative Fine-Tuning’]. Both show how much of the training text says that nothing is wrong. The sentence that denies a pericardial effusion is thus a familiar text, and the sentence that describes one is rare.

> **Calculation.** Share of negative statements in the reference reports: 14.8 ÷ (6.0 + 14.8) = 71%

**To remember.** Training rewards the likely next word. No part of this objective states that a missed finding is worse than an unusual sentence.

### Findings read from a report

To count errors, the findings have to be read from the text. On CT-RATE this is done by RadBERT, a language model that was trained on 800 reports labelled by hand and gives each of 18 findings a probability. Above 0.5 the finding counts as stated. The same program reads the report of the radiologist, and the two lists are compared. We call the resulting F1, averaged over the 18 findings, CE-F1 (see Lecture 1.3 §3). Unless another average is named, F1 in this lecture means this score. *Precision* is the share of the stated findings that the radiologist also stated. *Recall* is the share of the radiologist’s findings that the generated report states. F1, AUROC, and GREEN are written from 0 to 1, precision and recall in percent.

One rule of this program matters for the whole lecture. In the labels from which it learned, a finding that a report does not mention counts as absent [Hamamci et al. 2024b, Creating the CT-RATE dataset]. A report that says “no pericardial effusion” and a report that is silent on the pericardium receive the same label. The labels also contain no side, no size, and no degree of certainty.

GREEN works differently. A language model reads both reports, lists the statements that agree, and counts six kinds of error, among them false findings, missing findings, and wrong places [Ostmeier et al. 2024, Table 5]. The score is the share of the agreeing statements among agreements and serious errors, that is errors that could change a clinical decision [Ostmeier et al. 2024, Section 3.2 GREEN Score]. It covers findings outside the list of 18. Agreement on normal organs counts as well.

**To remember.** The labels of a report record what is stated as present. Silence and denial look alike to them, and so do left and right.

### Knowledge in the internal states

A *probe* is a small network that is trained to read a finding from the internal states of a finished model. The model itself is not changed. If the probe ranks patients with the finding above those without it, the information is contained in the states. The study of SelfCue applied this to a generator with the encoder COLIPRI and the language model Llama 3.1 with 8 billion parameters (Liang et al. 2026d). The probe reached an AUROC of 0.848 on the embedding of the image and between 0.839 and 0.848 in every layer that was tested [Liang et al. 2026d, Section 3.2 The gap along the pipeline]. For the reports, the AUROC was calculated from the probabilities that RadBERT assigns to the finished text [Liang et al. 2026d, Section 3.1 Probing every stage]. It was 0.739. The difference of 0.109 is the surfacing gap, which we call the *gap* in the following.

Two limits belong to this measurement. The probe was trained on many thousand labelled scans. That it can read a finding does not prove that the language model could have used the information in the same way. And probe and report are both compared with labels that a program read from the radiologist’s report. A finding that the radiologist left out counts as absent in both (see Lecture 1.3 §1).

**To remember.** Compare a probe with the report before you change a model. If the probe fails too, look at the scan, the encoder, and the probe itself, since a probe on the mean of all tokens can miss a small finding. If it succeeds, look at the writing.

## 1. Five kinds of error

**In short.** A report can leave out a finding, invent one, deny one that is present, state a wrong side or place, or express a wrong degree of certainty. Each kind needs a measure of its own. The F1 of the 18 findings counts the first two and records a denied finding as a missing one. In the reports of one system, a judge counted more than twice as many missing findings as false ones.

### The kinds and their measures

Suppose that a model writes a report on the constructed scan. The table gives one example of each kind of error and names the measures that notice it.

| Kind of error             | Example for the constructed scan                                                                                                            | Measures that count it                                               | What the F1 of the labels records             |
|:--------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------|:----------------------------------------------|
| Missing finding           | the fluid around the heart is not mentioned                                                                                                 | recall, missing findings in GREEN                                    | a missed finding                              |
| False finding             | “consolidation in the left lower lobe”, an area of lung filled with something other than air, as in pneumonia, which the scan does not show | precision, false findings in GREEN                                   | a false finding                               |
| Denied finding            | “no pericardial effusion”                                                                                                                   | separate count of positive and negative statements                   | a missed finding, as if nothing had been said |
| Wrong side or place       | effusion “on the right”                                                                                                                     | questions on side and lobe, wrong places in GREEN                    | a correct finding                             |
| Wrong degree of certainty | “certainly no consolidation”, although the model was undecided                                                                              | comparison of stated confidence with the share of correct statements | nothing                                       |

A report contains further attributes that can be wrong, such as the size of a nodule or the comparison with an earlier scan. GREEN has categories for the severity and for comparisons [Ostmeier et al. 2024, Table 5]. They are treated with the scores in Lecture 4.4.

The table also shows why one score cannot describe a system. A model that writes both sides whenever it finds an effusion loses nothing in F1. A model that denies every finding has the same F1 as one that writes an empty report.

**To remember.** Decide first which error would matter in the intended use, and then choose the measure that counts it. The F1 of the labels counts two of the five kinds correctly.

### Counts for one system

How often do the kinds occur? For the generator of the SelfCue study without any remedy, GREEN’s judge counted on average 1.47 false findings, 3.45 missing findings, and 0.22 wrong places in each report [Liang et al. 2026d, Table 8]. The numbers cover all findings that a report may contain, and not only the 18. The counts come from a language model and were not checked by a radiologist in this study. They show the order of the first two kinds: for each false finding there were more than two missing ones.

The labels give the same picture. The scans contained on average 3.43 of the 18 findings. The reports stated 2.37, right or wrong, with a precision of 51% and a recall of 34% [Liang et al. 2026d, Table 7]. Precision and recall are averages over the findings. Denied findings are contained in the missing ones and are not counted separately here. §5 reports the study that did so.

What an error costs a patient depends on the finding and on whether a radiologist corrects the draft. The authors of CLarGen call a report that omits a nodule or invents an effusion potentially harmful [Maye-Lasserre et al. 2026, Section 1 Introduction]. None of the studies used here followed patients, so the harm of an error is not measured in this lecture.

**To remember.** In this system, missing findings were the most frequent error. Before you choose a remedy, count both kinds in your own reports, because most remedies trade one for the other.

## 2. Template collapse

**In short.** CT-CHAT wrote one identical, entirely normal report for 28.9% of 1,564 scans. Among the reports of radiologists, the most frequent one occurred in 0.8%. This pattern is called template collapse. Reports can also vary in their wording and still leave out most findings. A better encoder did not help in one set-up, but another set-up of the same study did better. Scores for the overlap of words did not show the failure.

### One report for many scans

Radiologists often repeat sentences, since many scans are normal in the same way. The authors of CLarGen counted how often the most frequent report of a system occurs among 1,564 scans of the CT-RATE validation set. The table gives the results, together with the number of distinct reports divided by the number of scans [Maye-Lasserre et al. 2026, Table in A.5 Additional Quantitative Analysis on Template Collapse, ‘A.5.1 Dominant Templ…] and two values of recall.

| Source of the reports            |                                                                                                          Most frequent report | Distinct reports | Recall, rarest quarter of the findings | Recall, most common quarter |
|:---------------------------------|------------------------------------------------------------------------------------------------------------------------------:|-----------------:|---------------------------------------:|----------------------------:|
| Radiologists                     |  0.8% [Maye-Lasserre et al. 2026, Table in A.5 Additional Quantitative Analysis on Template Collapse, ‘A.5.1 Dominant Templ…] |            96.9% |                                        |                             |
| CT-CHAT                          | 28.9% [Maye-Lasserre et al. 2026, Table in A.5 Additional Quantitative Analysis on Template Collapse, ‘A.5.1 Dominant Templ…] |            20.1% |                                     4% |                         21% |
| SAMF                             | 20.8% [Maye-Lasserre et al. 2026, Table in A.5 Additional Quantitative Analysis on Template Collapse, ‘A.5.1 Dominant Templ…] |             1.2% |                                     0% |                         19% |
| Reg2RG                           |  0.3% [Maye-Lasserre et al. 2026, Table in A.5 Additional Quantitative Analysis on Template Collapse, ‘A.5.1 Dominant Templ…] |            95.3% |                                     9% |                         20% |
| Hulu-Med                         |  0.7% [Maye-Lasserre et al. 2026, Table in A.5 Additional Quantitative Analysis on Template Collapse, ‘A.5.1 Dominant Templ…] |            99.2% |                                     6% |                         30% |
| CLarGen, the authors’ own system |  1.8% [Maye-Lasserre et al. 2026, Table in A.5 Additional Quantitative Analysis on Template Collapse, ‘A.5.1 Dominant Templ…] |            69.8% |                                    63% |                         62% |

CT-CHAT wrote one text for 452 of the 1,564 scans , and this text describes an entirely normal chest [Maye-Lasserre et al. 2026, A.5 Additional Quantitative Analysis on Template Collapse, ‘A.5.1 Dominant Template Analy…]. The authors call the pattern template collapse and define it as the tendency to write fluent but repetitive reports that leave out what is specific to the patient [Maye-Lasserre et al. 2026, Section 3 Method].

> **Calculation.** Reports of CT-CHAT that were one text: 452 ÷ 1,564 = 28.9%

Not every repeated report is an error. In CT-RATE itself, 63 of the 1,564 validation scans share their complete report with another one [Yu et al. 2026, C.1 Evaluation Metrics]. A share has to be compared with the share among radiologists on the same scans.

**To remember.** Count identical reports first. It takes one line of code, needs no labels, and reveals the most severe form of the failure.

### Varied wording without the findings

The table contains a second pattern. The reports of Reg2RG and Hulu-Med are almost all different from each other, as those of radiologists are. Yet their recall for the rarest quarter of the findings is below 10%, and their F1, like that of CT-CHAT and SAMF, remained below 0.20 [Maye-Lasserre et al. 2026, Section 5.1 Systematic Analysis on Template Collapse]. Different words are therefore no proof of different content.

The authors compared each generated report with typical normal reports, using the similarity of their embeddings. By this measure the reports of Reg2RG were the closest of all to normal ones, with 0.923, against 0.877 for CT-CHAT and 0.730 for CLarGen [Maye-Lasserre et al. 2026, Table 1]. They also counted how many pairs of adjacent words are effectively in use. The radiologists used 2,402 [Maye-Lasserre et al. 2026, Section 5.1 Systematic Analysis on Template Collapse] and the four compared systems between 271 and 1,393.

**To remember.** Unique reports do not exclude collapse. Also look at the recall of the most common findings, which was at most 30% in all four compared systems. A low recall of rare findings alone can also follow from the threshold (§3).

### Encoder and set-up

A weak encoder would be a simple explanation. The authors tested it by placing three encoders of increasing quality into one set-up (Maye-Lasserre et al. 2026). A classifier on the features of these encoders improved from an F1 of 0.385 to 0.512 [Maye-Lasserre et al. 2026, Section 5.4 Impact of Visual Encoder Quality]. The F1 of the reports remained between 0.184 and 0.193 [Maye-Lasserre et al. 2026, Section 5.4 Impact of Visual Encoder Quality]. The authors conclude that the objective of the training is the bottleneck. In their own system, which receives the findings of the classifier as text (§6), the same three encoders raised the F1 of the reports from 0.342 [Maye-Lasserre et al. 2026, Table 2] to 0.486 [Maye-Lasserre et al. 2026, Table 2].

The same paper shows that this result belongs to its set-up. A second model that reads only the image, with the best of the three encoders and an adapted language model, reached 0.294 [Maye-Lasserre et al. 2026, Table 5]. Two further ones reached 0.240 with Qwen and 0.316 with Llama [Maye-Lasserre et al. 2026, A.6 Image-Input VLM Ablation: Template Collapse Under Visual Conditioning]. In other studies on the same data set, models without any remedy reached 0.395 (SelfCue) and 0.440 (DCP-PD). A flat F1 near 0.19 is thus no general limit of models that write directly from the image. All these models still missed many findings. In the reports with Qwen, one text was repeated for 25.2% of the scans [Maye-Lasserre et al. 2026, Table in A.6 Image-Input VLM Ablation: Template Collapse Under Visual Conditioning].

As a cause, the authors suppose the strong imbalance of the classes and weak signals in the volume [Maye-Lasserre et al. 2026, Section 5.1 Systematic Analysis on Template Collapse], under which a training on the next word rewards the usual sentence. They present this as a hypothesis. §3 turns the first half of it into a calculation.

**To remember.** A flat score over several encoders points to the writing, but only for the set-up in which it was measured. Change the set-up as well before you blame the principle.

### Scores that do not show the failure

Scores for the overlap of words did not follow the F1 in this comparison. Over the five systems, the rank correlation with the F1 was −0.40 for ROUGE-L [Maye-Lasserre et al. 2026, Table in A.5 Additional Quantitative Analysis on Template Collapse, ‘A.5.1 Dominant Templ…] and −0.90 for BLEU-4 [Maye-Lasserre et al. 2026, Table in A.5 Additional Quantitative Analysis on Template Collapse, ‘A.5.1 Dominant Templ…]. SAMF had the highest ROUGE-L, 0.388 [Maye-Lasserre et al. 2026, Table 1], and its F1 of 0.097 was the lowest. CLarGen had a ROUGE-L of 0.298 [Maye-Lasserre et al. 2026, Table 5] and an F1 of 0.486. The usual sentences occur in almost every reference report, so that a normal report agrees with most of its text.

GREEN reads the content and is not free of the effect. Lee and colleagues kept the answers and the list of findings of their model, and supplied a usual opening for a part of the reports, which the model then continued [Lee et al. 2026, Section 5 Finding Recovery and Reference-Template Agreement, ‘Template sensitivity in an…]. GREEN rose by 0.047 [Lee et al. 2026, Section 5 Finding Recovery and Reference-Template Agreement, ‘Template sensitivity in an…], and 88% of the agreements that the judge had listed were statements of normality [Lee et al. 2026, Section 5 Finding Recovery and Reference-Template Agreement, ‘Template sensitivity in an…].

The low F1 might itself be an error of RadBERT. The authors of CLarGen tested this (Maye-Lasserre et al. 2026). Three other language models, from different makers, read the findings from the same reports. The lead of CLarGen over CT-CHAT was 0.287 with RadBERT and between 0.280 and 0.323 with the three others [Maye-Lasserre et al. 2026, Table 3]. On 60 reports of radiologists, RadBERT and each of the three agreed in at least 98.2% of the entries [Maye-Lasserre et al. 2026, Section 5.5 Robustness to Label Extractors]. The difference between the two systems therefore does not depend on the program that reads the reports. The check says nothing about whether the radiologists’ reports are complete.

**To remember.** Never accept a score for word overlap, or GREEN alone, as proof of content. Ask for recall and precision by finding, with the rare ones listed.

## 3. Rare findings and one threshold

**In short.** Assume that a model recognises every finding equally well and writes a finding when it is more likely than not. Rare findings then need far stronger evidence than common ones. In our calculation, with an AUROC of 0.85 for both, the model writes 72% of the nodules, which occur in 45% of the scans, and 15% of the pericardial effusions, which occur in 7%. A lower threshold raises the recall of the rare finding and adds many false ones. This is a prediction from a simple model. The next section tests it.

### Writing as a decision

At the place in the report where the pericardium is discussed, the model can continue with the sentence that denies an effusion or with the one that describes it. Greedy decoding takes the more probable one. If the probabilities of the sentences follow the probability of the finding, the model describes an effusion only when it considers one more likely than not. Nothing in the training tells the model to use another limit.

For a common finding this limit is easily reached. For a rare one it is not. Before the model has seen the image, the odds are 1.2 to 1 against a nodule and 13.3 to 1 against a pericardial effusion , if we take the frequencies of the validation set. The image has to outweigh these odds. The same degree of suspicion in the image can thus suffice for a nodule and be far too weak for an effusion.

> **Calculation.** Evidence needed for a probability of one half: Nodule: 0.550 ÷ 0.450 = 1.2; Pericardial effusion: 0.930 ÷ 0.070 = 13.3

**To remember.** Ask which limit a model applies before it states a finding. A limit of one half treats a missed finding and a false one as equally bad, and nobody may have chosen it for the use at hand.

### The calculation

We now calculate how much recall this costs. The assumptions are the following.

- **Two bell curves.** For each finding the model has an internal score. In scans without the finding, the scores follow a normal distribution with mean 0. In scans with it, they follow one of the same width with a higher mean. The distance between the means is called $\delta$ (see Lecture 1.3 §3).
- **Equal ranking.** The AUROC is 0.85 for every finding. This is close to the mean that the SelfCue study measured with its probe, 0.848, and that study does not list the values by finding.
- **Correct probabilities.** The model turns its score into the true probability of the finding, given the frequency of the finding.
- **One threshold.** The finding is written if this probability exceeds one half, for each finding separately.
- **Known frequencies.** We use those of the 1,564 validation scans, 45.0% for a nodule [Liang et al. 2026d, Table 9] and 7.0% for a pericardial effusion [Liang et al. 2026d, Table 9], as if they also held in the training.

An AUROC of 0.85 means that the two curves lie 1.47 standard deviations apart . The threshold on the score consists of two parts. The first is the middle between the curves, $\delta/2 = 0.73$, and is the same for all findings. The second part grows with the rarity of the finding. For the nodule it is small, and the threshold is 0.87. The curve of the scans with a nodule has its centre at 1.47, well above this value, and 72% of it lies to the right of the threshold . For the pericardial effusion the threshold moves to 2.50, far beyond the centre of the curve, and only 15% remain .

> **Calculation.** Distance between the two curves: AUROC 0.85: δ = √2 × Φ⁻¹(0.85) = 1.414 × 1.036 = 1.466

> **Calculation.** Nodule, present in 45.0% of the scans: Threshold: 1.466 ÷ 2 + ln(0.550 ÷ 0.450) ÷ 1.466 = 0.733 + 0.137 = 0.87; Share of the right curve above it: 1 − Φ(0.87 − 1.47) = 72%

> **Calculation.** Pericardial effusion, present in 7.0% of the scans: Threshold: 1.466 ÷ 2 + ln(0.930 ÷ 0.070) ÷ 1.466 = 0.733 + 1.765 = 2.50; Share of the right curve above it: 1 − Φ(2.50 − 1.47) = 15%

**Figure 1.** The same recognition and two thresholds. Both rows contain the same two curves, for scans without the finding (left) and with it (right). Only the dashed line differs. A finding is written when its score lies to the right of the line. For the nodule this holds for 72% of the scans that have one, and for the pericardial effusion for 15%. *Try:* choose the threshold with the highest F1, or raise the AUROC. *Simplified:* the curves are assumed and not measured. Each has the same area, although far fewer scans have the finding than not.

Figure 1 shows the two cases, and the table lists all four findings of the constructed scan.

| Finding                |                  Share of the scans | Threshold on the score | Recall | Precision |
|:-----------------------|------------------------------------:|-----------------------:|-------:|----------:|
| Nodule                 |                               45.0% |                   0.87 |    72% |       76% |
| Coronary calcification | 24.8% [Liang et al. 2026d, Table 9] |                   1.49 |    49% |       70% |
| Pleural effusion       | 12.1% [Liang et al. 2026d, Table 9] |                   2.09 |    27% |       67% |
| Pericardial effusion   |                                7.0% |                   2.50 |    15% |       65% |

The ranking is the same in every row. The precision falls a little, from 76% to 65%, and the recall falls to about a fifth. A model of this kind makes few false statements about rare findings and says little about them.

**Running example.** If the four findings of the constructed scan were decided independently at these rates, the report would state all four in 1.4% of the cases and none of them in 8.7% . On average it would contain 1.6 of the four. The pericardial effusion would be missed most often.

> **Calculation.** The constructed scan, four independent decisions: All four stated: 0.724 × 0.490 × 0.268 × 0.151 = 1.4%; None stated: 0.276 × 0.510 × 0.732 × 0.849 = 8.7%; Mean number stated: 1.6

**To remember.** At equal ranking, the calculation gives a recall of 72% for a finding in 45% of the scans and of 15% for one in 7%. Read the recall of rare findings on its own, since an average hides this difference.

### Other thresholds

The recall of a rare finding can be raised without any better recognition, by a lower threshold. Suppose the pericardial effusion is treated as if it occurred in half of the scans. The threshold then returns to the middle between the curves, and the recall rises from 15% to 77%. The price is high. Of 1,000 scans, 70 have an effusion. The model now finds 54 of them and also reports 216 effusions that do not exist, which gives a precision of 20% .

> **Calculation.** Threshold as if both classes were equally frequent, for the pericardial effusion: Threshold: δ ÷ 2 = 0.73. Recall 77%, false alarms in 23% of the scans without the finding; Of 1,000 scans, 70 have it: 54 found, 216 false alarms; Precision 20%

Between the two lies the threshold with the highest F1. If the probabilities are correct, it lies at half of the highest F1 itself [Lipton et al. 2014, Abstract]. For the pericardial effusion this is a probability of 21%. The recall is then 46% and the precision 37%, and the F1 rises from 0.24 to 0.41 . For the nodule the change is small, from 0.74 to 0.75. The gain from a better threshold is thus concentrated on the rare findings.

> **Calculation.** Threshold with the highest F1, for the pericardial effusion: Threshold 1.57, where the probability of the finding is 21%; Recall 46%, precision 37%, F1 0.41, against 0.24 at a probability of 50%

No threshold makes the model better at recognising the finding. It exchanges missed findings for false ones. In the figure, only the slider for the AUROC improves both. A better ranking helps a rare finding twice. It moves the curves apart, and it reduces the second part of the threshold, because the logarithm of the odds is divided by $\delta$.

**To remember.** The best threshold depends on the cost of a missed and of a false finding. F1 is one possible weighting of the two, and not the one of a hospital.

#### Derivation of the threshold (research level)

Let $\pi$ be the share of scans with the finding. The densities of the score $s$ are those of $\mathcal{N}(0,1)$ without and $\mathcal{N}(\delta,1)$ with the finding. Their ratio is $\exp(\delta s - \delta^2/2)$, and by Bayes’ rule the odds of the finding at score $s$ are

$$
\frac{P(\text{present}\mid s)}{P(\text{absent}\mid s)} = \frac{\pi}{1-\pi}\,\exp\!\left(\delta s - \frac{\delta^2}{2}\right).
$$

The odds equal 1 at the threshold

$$
t = \frac{\delta}{2} + \frac{1}{\delta}\ln\frac{1-\pi}{\pi}, \qquad \text{recall} = 1 - \Phi(t-\delta), \qquad \text{false alarms} = 1 - \Phi(t),
$$

where $\Phi$ is the cumulative standard normal distribution. The second term contains $1/\delta$, so that rarity weighs less when the ranking is better. At an AUROC of 0.75, the recall of the pericardial effusion is 1%, and at 0.95 it is 52%. For the nodule the values are 61% and 86%.

A limit other than one half, for example $\tau$, adds $\ln(\tau/(1-\tau))/\delta$ to the threshold. Training can produce the same shift: if a missed finding is given the weight $c$ in the loss, a yes becomes the better answer above the probability $1/(1+c)$ [Lee et al. 2026, Section 2.2 Cost-sensitive supervision at the decision tokens]. A weight of 4 thus stands for a limit of 20%.

**To remember.** Weighting the loss and lowering the threshold are the same operation in this model. If you derive both from the same costs, you apply the shift twice. A threshold that is fitted after the weighted training already takes the weights into account.

## 4. Tests of the prediction

**In short.** Systems without a remedy leave out rare findings more often than common ones, as predicted. In one study, a model trained without a higher weight for missed findings had an F1 of its answers of 0.51 with the usual limit and 0.61 with a fitted limit for each finding, at the same ranking of the scans. With the weights, the F1 was 0.61 with both limits. A third measurement, the loss of AUROC between the internal states and the report, is only somewhat larger for rare findings than for common ones. It cannot test the threshold, because it does not treat the report as a plain yes or no. How much of the gap comes from the threshold therefore remains open.

### Overview of the tests

Four measurements in the held studies, those collected for this series, bear on the prediction. They answer different questions.

- **Recall by finding** shows whether rare findings are left out more often. It cannot separate a high threshold from weak recognition, since both lower the recall.
- **Another limit at equal ranking** tests the threshold itself. If the F1 rises when only the limit for a yes is changed, the model contained information that the old limit did not use.
- **The AUROC of probe and report** shows how much of the ranking is lost on the way to the text, for each finding.
- **Questions with yes or no** show whether a published model can answer correctly what it does not write.

The third measurement does not test the threshold. The prediction describes a report that says yes or no, whereas the AUROC of the reports was calculated from graded probabilities that RadBERT assigns to the text. The numbers show that this matters. With a mean recall of 34%, a plain yes or no reaches a mean AUROC of at most 0.67, even without a single false finding, and the SelfCue study measured 0.739 .

> **Calculation.** Highest mean AUROC of a report that contains only yes and no: Mean of recall and specificity, with a mean recall of 0.338 and a specificity of at most 1; (0.338 + 1) ÷ 2 = 0.67

**To remember.** Before you test a prediction, check that it and the measurement describe the same quantity. A prediction for yes and no needs a test on yes and no.

### Recall of common and rare findings

The model makes a prediction for all 18 findings together. With the frequencies of the validation set and an AUROC of 0.85 for each, the mean recall should be 37%, the mean precision 68%, and each report should state 2.25 of the 18 findings . For the generator without a remedy, SelfCue reports a recall of 34%, a precision of 51%, and 2.37 stated findings [Liang et al. 2026d, Table 7]. The number of statements and the recall lie close to the prediction. The precision is clearly lower, so the reports contain more false findings than a model that uses its knowledge perfectly would write. One agreement of averages proves little, since many other models of the error could give the same mean.

> **Calculation.** Prediction for all 18 findings, AUROC 0.85 for each: Mean recall 37%, mean precision 68%, macro F1 0.47; Findings stated for each scan, right or wrong: 2.25

Recall by finding is more informative. In the evaluation of CLarGen, 112 scans contained a pericardial effusion [Maye-Lasserre et al. 2026, Table in A.5 Additional Quantitative Analysis on Template Collapse, ‘A.5.2 NLP and clinic…]. The four compared systems mentioned it in 0% to 5% of them (Maye-Lasserre et al. 2026). A second study counted statements by region of the chest for its own system, ConDiff, and three others, on 1,505 of the validation scans of CT-RATE (Li et al. 2026b).

| Finding              |     Statements in the reference | CT-GRAPH | DiffVP | Reg2RG | ConDiff |
|:---------------------|--------------------------------:|---------:|-------:|-------:|--------:|
| Nodule               | 699 [Li et al. 2026b, Table 23] |      38% |    67% |    17% |     66% |
| Enlarged lymph nodes | 334 [Li et al. 2026b, Table 23] |      12% |    15% |     2% |     48% |
| Consolidation        | 301 [Li et al. 2026b, Table 23] |      22% |    18% |     7% |     66% |
| Pleural effusion     | 168 [Li et al. 2026b, Table 23] |      33% |    35% |    13% |     78% |
| Pericardial effusion | 117 [Li et al. 2026b, Table 23] |       5% |    15% |     1% |     27% |

In every system the pericardial effusion had a much lower recall than the nodule, as the calculation says. (Enlarged lymph nodes between the lungs matter because they can be a sign of infection or cancer.) Frequency does not determine the whole order, however. In all four systems the pleural effusion was found more often than the enlarged lymph nodes, although it is only half as frequent. This is to be expected if the findings differ in how well they can be recognised, and equal recognition was one of our assumptions. The five findings are those with the most denied statements and are no random selection. DiffVP and ConDiff also receive the findings of a classifier (§6), so they are no plain generators.

**To remember.** A low recall for a rare finding fits the threshold. A low recall for a frequent one points to another cause, such as weak recognition or a collapsed writer (§2). Compare a finding with others of the same frequency before you name the cause.

### Measured test of the threshold

A prediction is tested best by an intervention. Lee and colleagues let a model answer yes or no for each of the 18 findings before it writes the report (Lee et al. 2026). Starting from one and the same state of the training, they compared four variants on 3,002 volumes of CT-RATE. All four write a list of findings with their state before the report. In two variants, a missed positive finding received a higher weight in the loss. The weight was estimated for each finding on training patients, from the threshold with the highest F1 [Lee et al. 2026, Section 2.2 Cost-sensitive supervision at the decision tokens]. It was largest for the pericardial effusion, 5.40 [Lee et al. 2026, Table 7], and smallest for the pleural effusion, 1.18 [Lee et al. 2026, Table 7].

| Variant                                      |                F1 of the reports | Precision | Recall |
|:---------------------------------------------|---------------------------------:|----------:|-------:|
| List only, neither answers nor weights       | 0.542 [Lee et al. 2026, Table 4] |       52% |    59% |
| Weights on the names of findings in the text | 0.539 [Lee et al. 2026, Table 4] |       50% |    60% |
| Answers without weights                      | 0.505 [Lee et al. 2026, Table 4] |       68% |    44% |
| Answers with weights                         | 0.592 [Lee et al. 2026, Table 4] |       56% |    66% |

The two variants with answers differ in the weights. The weights moved the recall from 44% to 66% and the precision from 68% to 56%. The answers of both variants ranked the scans almost equally, with a difference in AUROC of 0.0016 [Lee et al. 2026, Section 4.3 Coupling finding decisions with positive-answer weighting].

The authors also moved the limit without any training. They took the probability of a yes for each answer and replaced the limit of one half by a threshold for each finding, fitted on other patients. The F1 of the answers without weights rose from 0.508 to 0.610, and that of the answers with weights from 0.609 to 0.614 [Lee et al. 2026, Section 4.3 Coupling finding decisions with positive-answer weighting]. The authors conclude that much of what was missing in the answers without weights remained in their probabilities [Lee et al. 2026, Section 4.3 Coupling finding decisions with positive-answer weighting]. These values belong to the answers and not to the reports.

The weight acts on the threshold because it changes the probability that the model learns. With the weight of 5.40 for the pericardial effusion, a yes has the lower expected loss as soon as the real probability exceeds [Lee et al. 2026, Section 2.2 Cost-sensitive supervision at the decision tokens] 16% instead of 50% . Other authors put weights into the training of a classifier whose findings the writer receives (§6). CLarGen uses the focal loss [Maye-Lasserre et al. 2026, Section 3 Method, ‘Stage 1: Latent query transformer for clinical perception’], which gives more weight to rare findings and less to cases that are already classified well [Lin et al. 2017, Abstract]. DCP-PD weights each finding by the ratio of scans without it to scans with it [Wang et al. 2026a, Appendix 0.B Training and Implementation Details, ‘0.B.2 Training and Implementation Deta…]. Neither study prints a comparison without the weights.

> **Calculation.** Probability from which a yes has the lower expected loss, pericardial effusion: 1 ÷ (1 + weight); 1 ÷ (1 + 5.40) = 16%

One finding was an exception. For the hiatal hernia, a part of the stomach that has slipped into the chest and can cause heartburn, the ranking itself improved with the weights [Lee et al. 2026, Section 4.3 Coupling finding decisions with positive-answer weighting]. All these are results of the authors on their own models, with one training each.

The same study placed the reports beside a readout, a classifier on the visual tokens that was trained beside each generator without influencing it [Lee et al. 2026, Section 3 Experimental Setup, ‘Measuring the perception–report gap’]. It did so for the model that writes the report directly, for one that first writes a list of findings with their state and place, and for the one with weights that first answers yes or no and then writes the list. All three were tested on the 3,002 volumes. The readout was used in two ways. In the first, each finding was called positive in exactly as many volumes as in the reports [Lee et al. 2026, Section 3 Experimental Setup, ‘Measuring the perception–report gap’]. In the second, the threshold with the highest F1 was chosen on 80% of the validation patients and applied to the other 20% [Lee et al. 2026, Section 3 Experimental Setup, ‘Measuring the perception–report gap’], in turn for each fifth.

| Model                                              |                F1 of the reports | F1 of the readout, same number of positive calls | F1 of the readout, fitted thresholds | AUROC of the readout |
|:---------------------------------------------------|---------------------------------:|-------------------------------------------------:|-------------------------------------:|---------------------:|
| Report directly                                    | 0.393 [Lee et al. 2026, Table 3] |                                            0.476 |                                0.603 |                0.870 |
| List of findings first                             | 0.545 [Lee et al. 2026, Table 3] |                                            0.601 |                                0.614 |                0.871 |
| Weighted answers of yes or no first, then the list | 0.628 [Lee et al. 2026, Table 3] |                                            0.627 |                                0.628 |                0.885 |

**To remember.** Compare variants at equal ranking to see whether a training changed the knowledge or only the answers. When you place a report beside a classifier, state how many positive calls each of them makes, and on which patients the thresholds were chosen.

### Loss of AUROC by frequency

The SelfCue study gives the difference in AUROC between the probe and the report for each of the 18 findings, in three generators (Liang et al. 2026d). Figure 2 places them by frequency.

**Figure 2.** Measured loss of AUROC between probe and report. Each point is one of 18 findings, placed by its frequency. The lines give the mean of the six rarest, the six middle, and the six most frequent findings. The means lie between 0.09 and 0.14, and single findings lie between 0.04 and 0.20. *Try:* change the generator. *Simplified:* one value for each finding, without its uncertainty. The second generator was tested on 2,987 volumes, and its points stand at the frequencies of the 1,564 scans.

The loss was 0.123 for the pericardial effusion [Liang et al. 2026d, Table 9] and 0.125 for the nodule [Liang et al. 2026d, Table 9]. For the six rarest findings the mean was 0.135, for the six in the middle 0.095, and for the six most frequent 0.098 . The six rarest had the largest mean in the other two generators as well. The authors also note that the gap was widest for the rarest group and that it separates the groups far less than the gain from their remedy does [Liang et al. 2026d, C.3 Clinical efficacy].

> **Calculation.** Difference in AUROC by rarity, first generator: Six rarest findings: 0.135; Six in the middle: 0.095; Six most frequent: 0.098; All 18: 0.109

A rank correlation summarises the 18 points. It is −1 if the loss always falls with rising frequency, and near 0 if there is no order. We calculated −0.17, −0.25, and −0.30 for the three generators . With only 18 findings, random orders give values at least this far from zero in 23% to 49% of the cases. The three results are also not independent, because the findings are the same. The data are thus compatible with no relation and with a weak one. Frequent findings lose ranking on the way to the text as well.

> **Calculation.** Rank correlation between prevalence and measured difference: Spearman, over 18 findings; First generator −0.17, second −0.25, third −0.30; Random orders of the 18 values give a correlation at least as far from zero in 49%, 33%, and 23% of the cases

What this says about the cause is open. The graded values of RadBERT may hide a loss that grows with rarity. The authors found that the best limits on these values differ between the findings and mostly lie far below one half [Liang et al. 2026d, B.2 Thresholds and F1 max mathrmF1max]. The probe may also recognise some findings better than others, and the study gives only the differences, not the values themselves.

A second study shows a gap between probe and report in the F1. On the 18 findings and the 3,039 validation volumes of CT-RATE, a probe on the encoder VoxelFM reached 0.581, as quoted in the study of NV-Reason-CT [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’], and a report generator on the same frozen encoder 0.432 [Moreno-Aguado et al. 2026, Section 2.6 Report Generation]. The two values were not obtained in quite the same way. The probe was trained on the labels themselves and gives its answer directly, whereas a language model had to read the findings from the reports [Moreno-Aguado et al. 2026, Section 4.5 Report Generation]. The authors of VoxelFM tested their own encoder, and an F1 depends on the threshold, so this gap cannot be compared in size with the loss of AUROC above.

**To remember.** A loss of ranking between the states and the text is not limited to rare findings. Examine the common ones as well.

### Questions with yes or no

The authors of DeCAD took five published models and asked for each finding whether it is present, to be answered with yes or no [Wang et al. 2026h, Section 2.1 Evaluation Protocol, ‘Aligned evaluation’]. The same models also wrote reports for the same scans of CT-RATE (Wang et al. 2026h). For all five, the F1 of the answers was higher than that of the reports. For Hulu-Med with 7 billion parameters it was 0.463 against 0.213, and the recall 87% against 15% [Wang et al. 2026h, Section 2.2 The Diagnosis-to-Report Gap in MedVLMs].

The recall of 87% seems to show that the model knows the findings and does not write them. The precision has to be read with it. It was 33% for the answers [Wang et al. 2026h, Table 1] and 53% for the reports [Wang et al. 2026h, Table 1]. Counted over all findings, the model answered yes to about 9 of 18 questions for each scan, while 3.4 findings were present . A model that ignores the scan and always says yes has a recall of 100% and, averaged over the findings, an F1 of 0.307 . The authors made the same check on their scans and obtained 0.310 [Wang et al. 2026h, E.3 Additional Analysis of Diagnostic VQA, ‘E.3.2 How the disease-specific yes/no formula…].

> **Calculation.** Answers of yes for each scan: Counted over all findings: recall 88.6%, precision 32.5%, and 3.43 findings present; 3.43 × 0.886 ÷ 0.325 = 9.4 of 18

> **Calculation.** A model that always answers yes: Precision = prevalence, recall = 100%, F1 = 2π ÷ (1 + π); Pericardial effusion: 0.140 ÷ 1.070 = 0.131. Nodule: 0.900 ÷ 1.450 = 0.621; Mean over the 18 findings: F1 0.307, precision 19%

They added two measurements that separate habit from knowledge. The AUROC was calculated from the probability of a yes and does not depend on how often the model says yes. It lay between 0.645 for Lingshu [Wang et al. 2026h, Table 12] and 0.823 for RadSight [Wang et al. 2026h, Table 12]. In a control, each scan was replaced by that of another patient, and the AUROC fell to between 0.51 and 0.53. The answers therefore do contain knowledge about the patient. It is the AUROC and the exchanged scan that show this, and not the recall: with the wrong scan, CT-CHAT still had a recall of 80%.

Answers of the five models

The table lists the reports and answers of the five models beside those of a model that always says yes.

| Model                   | F1 of the reports | F1 of the answers | Recall and precision of the answers |                AUROC of the answers | F1 of the answers, scan of another patient |
|:------------------------|------------------:|------------------:|------------------------------------:|------------------------------------:|-------------------------------------------:|
| Always yes              |                   |             0.310 |                        100% and 19% |                                 0.5 |                                      0.310 |
| CT-CHAT                 |             0.178 |             0.314 |                         85% and 23% | 0.697 [Wang et al. 2026h, Table 12] |                                      0.267 |
| MedGemma 1.5, 4 billion |             0.137 |             0.206 |                         28% and 34% | 0.701 [Wang et al. 2026h, Table 12] |                                      0.121 |
| Lingshu, 7 billion      |             0.071 |             0.246 |                         59% and 28% | 0.645 [Wang et al. 2026h, Table 12] |                                      0.208 |
| Hulu-Med, 7 billion     |             0.213 |             0.463 |                         87% and 33% | 0.809 [Wang et al. 2026h, Table 12] |                                      0.270 |
| RadSight, 8 billion     |             0.346 |             0.497 |                         67% and 45% | 0.823 [Wang et al. 2026h, Table 12] |                                      0.207 |

The F1 of MedGemma and Lingshu lies below that of a constant yes, and that of CT-CHAT hardly above it. The knowledge is clearest for Hulu-Med and RadSight, whose answers lose most with the wrong scan.

**To remember.** Compare the F1 of answers with that of a constant yes before you compare models with each other. Below it, saying yes to every question would have scored higher.

**To remember.** High recall in answers does not prove that the model knows the finding. Ask for the AUROC and for the result with exchanged scans, and compare the F1 with that of a constant yes, which is $2\pi/(1+\pi)$ for a finding with frequency $\pi$.

## 5. Negation, side, and certainty

**In short.** The labels of CT-RATE cannot tell a denied finding from an omitted one, and they ignore the side. One of the held studies on CT counted denied findings separately. It found between 20 and 64 in every 100 reports, depending on the system. In reports written by models, the judge GREEN did not punish a denial more than silence, and in one analysis it even scored slightly higher. Stated confidence is a further attribute of a report. It was far too high in a model for chest radiographs until it was trained for this purpose.

### Denied findings

“Pericardial effusion was not observed” and no word on the pericardium lead to the same label. For the reader they are not the same. Silence leaves the question open, and a denial answers it wrongly. The authors of ConDiff, citing others, write that a denial of a present finding can delay the diagnosis [Li et al. 2026b, Section 1 Introduction]. We suppose that a reader then has less reason to look again.

The authors of ConDiff counted both (Li et al. 2026b). A program divided the reports into positive and negative statements about 192 kinds of observation. A *false negation* is a stated negative for something that the reference report calls present [Li et al. 2026b, Section 4.1 Experimental Settings, ‘Evaluation metrics’]. In the reports of Reg2RG for 1,564 validation scans of CT-RATE there were 64.2 per 100 reports, and in those of ConDiff 20.5 [Li et al. 2026b, Section 4.2 Comparison with State-of-the-Art Methods]. ConDiff, the authors’ own system, plans the statements before it writes them. It plans a negative only if the expected cost of an error is small enough. Two further systems lay between these values, with between 1.6 and 2 times the number of ConDiff [Li et al. 2026b, Section 4.2 Comparison with State-of-the-Art Methods]. When ConDiff had to plan a negative for every finding that its classifier considered unlikely, the number rose to 52.8 [Li et al. 2026b, Section 4.3 Ablation Study, ‘Effect of three-state constraint planning’].

A usual sentence can deny a finding by accident. ConDiff had once planned to report an effusion, but the sentence on the thickening of the pericardium, the sac around the heart, which can be a sign of inflammation, denied the effusion with it [Li et al. 2026b, Appendix F More Examples and a Failure Case].

The count has its own limits. What counts as denied depends on the wording. For enlarged lymph nodes, the program’s reading of the *reference* reports disagreed with the labels of CT-RATE in 70 of 398 positive scans [Li et al. 2026b, Table 5], for which it noted a negative statement. In 67 of the 70, the sentence denied only *pathologically* enlarged nodes [Li et al. 2026b, Appendix B Method Details, ‘Label check’], so program and label understood the finding differently. The same finding is among those most often falsely denied in the generated reports.

In the held texts, we found no second study on CT that reports how often written reports deny a present finding. Others touch the subject. The metric POLAR counts errors on normal and abnormal statements separately [Buess et al. 2026 (POLAR), Section 1 Introduction] for several kinds of images, CT among them. A denied finding is no category of its own there.

**To remember.** Count stated negatives that contradict the reference, beside the missing findings, since an empty report denies nothing. If your score uses labels only, a model can turn its omissions into denials without any change in the score.

### The value of a denial in the scores

The same study asked how scores react to the two errors. First, the authors changed reports of radiologists by hand-made rules. In 504 of them they either removed the sentence on one finding or replaced it by its denial. The F1 of the labels, here weighted by the number of scans with each finding [Li et al. 2026b, Appendix E Additional Results, ‘Results per finding’], was calculated over all 1,564 reference reports, the unchanged ones included, and was the same for both changes, 0.937 [Li et al. 2026b, Table 15]. GREEN noticed the denial and subtracted 0.035 more for each changed report [Li et al. 2026b, Appendix D Evaluation Details, ‘Controlled edits’].

The second test used 7,820 reports written by five systems, four of them variants by the authors. Here the result was different. Compared with silence on the same scan, a false negation went together with a GREEN that was higher by 0.010, as much as for a correct statement of the finding [Li et al. 2026b, Section 4.4 Analysis, ‘False negations in existing metrics’]. The interval reaches from 0.002 to 0.020 [Li et al. 2026b, Table 14]. Over 14 systems the value was 0.006, with an interval that includes zero [Li et al. 2026b, Table 14]. The advantage of a denial is therefore uncertain. A penalty for it was not found. This is a statistical relation and no controlled change of single sentences. A judge that recognises a contradiction in a clean text may miss it in the texts of real models, or other differences between the reports may outweigh the penalty.

This matters for training. A model that is rewarded with such a score is not discouraged from denying what it does not see (see Lecture 4.2 §2).

**To remember.** Test a score on edited reports and on generated ones. A judge that passes the first test may still overlook denials in the second.

### Side and place

A label states that an effusion is present and not on which side. Lecture 2.2 §5 collects the measurements. Most public CT encoders hardly prefer the sentence with the correct side to the one with the wrong side. For written reports on chest CT there are a few studies, each by the authors of a model, and they score different things.

Among findings that the reports of Lee and colleagues stated and that the reference placed on one side, 51% of 901 cases were described as present on both sides [Lee et al. 2026, Appendix C Paired Report Examples, ‘Finding presence and spatial description’].

Two systems of §6 were tested on places as well. In both, a better F1 did not mean better places. DCP-PD wrote reports with the same F1 with and without the image, and only questions on the lobe became worse without it [Wang et al. 2026a, Section 4.3 Ablation Studies]. When a set of rules added missing findings to finished drafts, the wrong places rose from 0.17 to 0.23 for each changed report [Liang et al. 2026e, Table 10].

**Running example.** A report that states “small pleural effusions on both sides, calcified coronary arteries, no pericardial effusion, nodule in the right lower lobe” receives three correct findings and one miss from the labels. A radiologist would correct two statements: the effusion that does not exist on the right, and the denial.

**To remember.** Ask separately for the correct side, the wrong side, and both sides. A report that names both can seem correct on a question that asks for one.

### Degree of certainty

Radiologists express how sure they are, with words such as “probable” or “cannot be excluded”. The labels remove this. A model could state its confidence, which would tell the radiologist which sentences to check first. This is useful only if the confidence is calibrated: among statements given with 80%, about 80% should be correct.

Stated confidence and calibrated probabilities

A probability can be attached to a finding in two ways, as a confidence that the language model writes itself or as the output of a classifier.

The authors of ConRad asked a language model for chest radiographs to write a confidence for its own report (Bani-Harouni et al. 2026). The expected calibration error, the mean distance between stated confidence and actual quality, was 0.642 on a scale from 0 to 1 [Bani-Harouni et al. 2026, Table 1]. The model was far too confident. After a training that rewards honest confidence it was 0.106 [Bani-Harouni et al. 2026, Table 1]. For single sentences it fell from 0.438 [Bani-Harouni et al. 2026, Table 2] to 0.239 [Bani-Harouni et al. 2026, Table 2], and the confidence separated correct from wrong sentences only moderately, with an AUROC of 0.633. When all sentences below the highest confidence were deleted, GREEN fell from 0.262 to 0.097 [Bani-Harouni et al. 2026, Section 4 Results and Discussion, ‘Report-level Confidence Calibration’], because correct statements were removed as well. The authors therefore advise to mark uncertain sentences and not to remove them. In the held texts, we found no such training for CT reports. How training with rewards works in general is explained in Lecture 4.2 §1.

A classifier gives a probability without writing. FORA recognises about a thousand kinds of finding on CT and other images. Its calibration was tested on data that had been held back, for 900 findings on CT with at least ten positive cases [Er et al. 2026, Section 4.9 Evaluation of finding recognition]. The median error was 0.0003 for each finding [Er et al. 2026, Section 2.2 Recognition performance exceeds existing CT models in every examination type]. This looks perfect and has to be read with the frequencies. The findings occurred in 1.10% of the cases on average, and the mean prediction was 1.09% [Er et al. 2026, Section 2.2 Recognition performance exceeds existing CT models in every examination type]. For a finding that is almost always absent, a constant small probability already has a very small error. The value also describes the classifier. How well the sentences of FORA’s reports are calibrated was not measured.

**To remember.** Read a calibration error beside the frequency of the finding, and check whether it belongs to the classifier or to the written sentence.

The box can be summarised in one point: where written confidence was measured, for reports on chest radiographs, it was unreliable before a special training, and small probabilities of rare findings look calibrated almost by themselves.

**To remember.** Do not rely on a confidence that a model writes until it has been compared with the share of correct sentences, and until it is higher for correct sentences than for wrong ones. The same confidence beside every sentence can be calibrated and is of no use. If it passes both tests, use it to decide what to check first, and not what to delete.

## 6. Remedies

**In short.** Five kinds of remedy tested on chest CT can be compared: the names of the findings in the prompt, a decision before the text, the output of a classifier as an additional input, rules that correct a finished draft, and a training that prefers complete reports. Each of them raised the recall in most of the tests that give it, and nearly all also raised the number of false findings. SelfCue, which gives the writer its own internal findings, is the exception. Higher precision is no proof of fewer false findings, because the reports also state more. A classifier alone often reaches the same F1 as the improved report.

### Overview

The table compares the remedies by what they add. The rows come from different studies with different models, so that the F1 values must be compared within a row only. All results were obtained by the authors of the method, on CT-RATE unless the row names other scans. Where a study does not count false findings, we estimated them from precision and recall, if it gives them. For the study with answers of yes or no, the table shows these two values themselves. A factor of 2 means twice as many false findings as before. These factors are rough, above all for models with a very low recall. In a test on the values of DeCAD, they were between 0.59 and 1.48 times the factors from counted findings .

> **Calculation.** False findings after the remedy, as a multiple of those before: Ratio of the recalls × ratio of (1 − precision) ÷ precision, from averages over the findings, so rough; Findings named in the prompt: CT-CHAT 4.2, MedGemma 6.4, Lingshu 7.4, Hulu-Med 9.5, RadSight 1.7; List before the report, ULTRA: 1.1; DCP-PD: 2.0 with the authors’ classifier, 1.5 with the stronger one; DeCAD, a separate classifier against its own list: 1.9; Test of this way with DeCAD, which prints both kinds of average for five models and five kinds of report: over 50 comparisons, the rough factor was 0.59 to 1.48 times the counted one

| Remedy                                                                            | F1 before and after                                                                       | False findings before and after                                         | What it needs                                                            |
|:----------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------|:------------------------------------------------------------------------|:-------------------------------------------------------------------------|
| The 18 findings named in the prompt, five models (Wang et al. 2026h)              | 0.071 to 0.346, and 0.108 to 0.380                                                        | more in all five, by our estimate several times as many in four of them | another request                                                          |
| Answers of yes or no before the report, with weights (Lee et al. 2026)            | 0.393 and 0.628                                                                           | not counted, precision 58% and 57%, recall 32% and 71%                  | new training                                                             |
| List of findings before the report, DeCAD, five models (Wang et al. 2026h)        | 0.177 to 0.377, and 0.307 to 0.450                                                        | 0.6 to 1.3, and 0.9 to 1.8 for each report                              | new training                                                             |
| List of findings before the report, ULTRA (Yu et al. 2026)                        | 0.535 and 0.591                                                                           | about as many, by our rough estimate                                    | new training                                                             |
| List of findings before the report, ORGANIC-3D (Liu et al. 2026b)                 | 0.198 and 0.568, and 0.109 and 0.377 on abdominal scans                                   | not given, and no precision or recall                                   | new training                                                             |
| Findings of a classifier as text, DCP-PD (Wang et al. 2026a)                      | 0.440, and 0.530 or 0.603                                                                 | factor of 2.0 or 1.5                                                    | classifier and new training                                              |
| Findings of a classifier and similar reports, CLarGen (Maye-Lasserre et al. 2026) | 0.240 and 0.316 for two models with the image, 0.497                                      | 0.7 and 0.9, and 3.0 for each report                                    | classifier, collection of reports, and no training of the language model |
| Findings of the writer’s own states, SelfCue (Liang et al. 2026d)                 | 0.395 and 0.481                                                                           | 1.47 and 1.19 for each report, by GREEN                                 | probe, new training, two passes                                          |
| Rules on the finished draft (Liang et al. 2026e)                                  | 0.462 and 0.577                                                                           | 1.22 and 1.71 for each changed report, by GREEN                         | three classifiers, organ masks, development cases                        |
| Preference training, FORA (Er et al. 2026)                                        | 0.385 and 0.592, counted over all findings together, on 500 scans of one hospital network | about 0.5 and 2.2 for each report                                       | pairs of better and worse reports                                        |

A classifier without any report is a useful point of comparison. Two studies placed it beside a generator without any of these remedies, for each of the 18 findings. A classifier on the same visual features had the higher F1 for 17 of them, with the last about equal [Wang et al. 2026a, Section 4.2 Main Results], or for all of them [Moreno-Aguado et al. 2026, Section 3.5 Limited Evidence for Report Generation]. The distance is not always large. In the study of ULTRA, the best reports of the authors’ own system reached 0.603 [Yu et al. 2026, Table S17] and a linear classifier on the original encoder 0.623 [Yu et al. 2026, Table S19]. NV-Reason-CT, a system with another encoder that was trained as a whole, reached 0.623 as well on the same scans [Yu et al. 2026, F.3 Abnormality Information in Image Features and Generated Reports, ‘Transfer to Generat…]. A report has to justify itself by what the list of findings does not contain: place, size, degree, and connection with the history of the patient.

**To remember.** Ask every remedy for two numbers, the findings it recovers and the false ones it adds. A gain in F1 alone does not show the second.

### Findings named in the prompt

The simplest remedy changes only the request. The authors of DeCAD named the 18 findings in the prompt and left the scans and the weights of the models as they were (Wang et al. 2026h). The F1 rose in all five models, for Hulu-Med from 0.213 to 0.361, while the precision fell from 53% to 31% [Wang et al. 2026h, Table 11]. In three of the five, the prompt had more effect than a further training on reports [Wang et al. 2026h, E.2 Comparison of Diagnostic Guidance Strategies, ‘E.2.2 Disease list prompting guidance’]. The precision fell in all five. A model that is asked for a finding by name mentions it more often, whether it is present or not. The list that DeCAD learns in training reached a higher F1 than the prompt in all five [Wang et al. 2026h, E.2 Comparison of Diagnostic Guidance Strategies, ‘E.2.2 Disease list prompting guidance’].

**To remember.** Test the prompt before you train, since it needs no training. Count the false findings in the same test, because the recall alone will look like a success.

### Decision first

This remedy changes the order of the text. The model first decides on every finding and then writes the report, which can read these decisions. The decision no longer has to compete with the usual sentence for the same place in the text.

Lee and colleagues let the model answer yes or no for 18 findings, then write a list of findings with their state and place, and then the report (Lee et al. 2026). Compared with the direct report, the F1 rose from 0.393 to 0.628. A model that writes only the list first reached 0.545. The authors compared these two under equal conditions and found a gain of 0.083, with an interval from 0.071 to 0.095 [Lee et al. 2026, Section 4.1 Benchmark performance and text agreement]. In the comparison of §4, the answers without weights gave an F1 of 0.505, against 0.542 for the list alone. The recall was 44% instead of 59%, and the precision 68% instead of 52%.

The report follows the decision. When the authors changed a no to a yes by hand, the finding appeared in 92% of the reports, and after the opposite change it remained in 5.4% [Lee et al. 2026, Section 4.4 Decisions link visual evidence to report content]. This held even when the imposed yes was wrong.

Compared with the direct report, the precision hardly changed, from 58% to 57%, while the recall rose from 32% [Lee et al. 2026, Table 3] to 71% [Lee et al. 2026, Table 3]. The overlap of words with the reference fell, with BLEU-4 at 0.279 for the direct reports [Lee et al. 2026, Table 2] and 0.237 for the new ones.

DeCAD follows the same idea with a list of the positive findings (Wang et al. 2026h). For comparison, each of five models was also trained on reports alone. The list raised the F1 in all five, for Hulu-Med from 0.377 [Wang et al. 2026h, Table 1] to 0.450 [Wang et al. 2026h, Table 1]. The precision rose by 1.5 to 4.7 points in four of them. This does not mean fewer false findings, because the reports also stated more. By our estimate the number of false findings fell in none of the five models. It stayed almost equal for MedGemma and Hulu-Med and doubled for CT-CHAT .

> **Calculation.** False findings for each report, before and after the list: 3.43 × recall × (1 − precision) ÷ precision, with values counted over all findings; CT-CHAT: 0.9 and 1.8; MedGemma: 1.0 and 1.0; Lingshu: 0.6 and 0.9; Hulu-Med: 1.0 and 1.0; RadSight: 1.3 and 1.5; 3.43 is the mean number of present findings in 1,564 scans of the validation set

The authors of ULTRA tested such a list on their own model and changed nothing else (Yu et al. 2026). On 3,039 volumes, the F1 rose from 0.535 [Yu et al. 2026, Table 8] to 0.591, with a recall of 61% instead of 51% and almost the same precision [Yu et al. 2026, Table 8]. In the study of DeCAD, a list that states only whether the scan is normal did not help [Wang et al. 2026h, E.4 Coverage of Diagnostic Supervision, ‘How much diagnostic supervision is needed?’].

ORGANIC-3D shows the largest rise, from a low starting value (Liu et al. 2026b). In the last step of its development, only the reports used for the training changed. They first list the findings that are present [Liu et al. 2026b, Section 3.3 ORGANIC-3D VLM, ‘Training’]. The F1 of the reports rose from 0.198 to 0.568 on CT-RATE and from 0.109 to 0.377 on the abdominal scans of the Merlin data [Liu et al. 2026b, Table 4]. On CT-RATE, the version before this step was no better than plain fine-tuning, which had 0.226 [Liu et al. 2026b, Table 4]. The authors tested their own model and print one value for each version. Without precision and recall, the price in false findings remains unknown.

**To remember.** A decision before the text helps if it is made for each finding and at a threshold that suits rare findings. The report repeats the decision, so test the decision for false findings first.

### Output of a classifier

This remedy takes the decision away from the language model. A classifier reads the image and its findings are given to the language model as text.

**CLarGen** trains a classifier with one query for each finding and a loss that favours rare findings. A finished language model, which is not trained further, receives the list of findings and five reports of similar scans, and it receives no image (Maye-Lasserre et al. 2026). The F1 was 0.497 in this evaluation, against 0.240 and 0.316 for two models that read the image, and the rare findings were written as often as the common ones (§2). The price lies in the false findings. The reports stated 5.25 findings, while 3.43 were present [Maye-Lasserre et al. 2026, Table in A.6 Image-Input VLM Ablation: Template Collapse Under Visual Conditioning]. By our calculation, about 3.0 of them were false, against 0.7 and 0.9 for the two other models . The language model corrected little of its input. It repeated 84% of the false findings of the classifier [Maye-Lasserre et al. 2026, Table in A.6 Image-Input VLM Ablation: Template Collapse Under Visual Conditioning] and lost 12% of the correct ones.

> **Calculation.** False findings for each report: Findings stated − findings present and stated, with 3.43 present; CLarGen: 5.25 − 0.656 × 3.43 = 3.0; Image to Qwen: 1.51 − 0.245 × 3.43 = 0.7. Image to Llama: 1.97 − 0.315 × 3.43 = 0.9

**DCP-PD** gives the findings of a classifier to a model that also reads 256 visual tokens (Wang et al. 2026a). The F1 rose from 0.440 to 0.530 with the authors’ own classifier and 0.603 with a stronger one from outside [Wang et al. 2026a, Table 1]. With their own, the precision fell from 52% [Wang et al. 2026a, Table 1] to 47%. On scans of another hospital, the data set RAD-ChestCT, the F1 rose from 0.395 [Wang et al. 2026a, Table 5] to 0.477 [Wang et al. 2026a, Table 5] and 0.503 [Wang et al. 2026a, Table 5]. This is the only remedy of this section that was compared with the same model without it on scans of a hospital that was not in the training.

How the writer is trained decides whether it still looks at the image. If it always receives the correct findings during the training, it learns to copy. Without the text of the classifier, its F1 then fell to 0.094 [Wang et al. 2026a, Table 7]. The authors therefore deleted each finding at random with a fixed probability, so that some had to be found in the image. Figure 3 shows the effect.

**Figure 3.** A writer with and without the findings of a classifier. F1 of the reports on CT-RATE, for writers trained with different shares of deleted findings. Without any deletion, the writer fails as soon as the findings are missing. With deletion it recovers a part, and at every share it remains below the model that was trained without a classifier (dashed line). For reports that do receive the classifier’s findings, deletion changes the F1 little, and large shares lower it slightly. *Try:* change to recall. *Simplified:* each point is one training, and the lines only connect the points.

A high F1 with a classifier does not show that the scan is read. A version without any visual tokens reached 0.600 [Wang et al. 2026a, Table 8], against 0.603 with them [Wang et al. 2026a, Table 8]. Only the questions on the lobe told the two apart (§5). Lecture 2.3 §4 describes tests that change the image.

One study compared this remedy with a decision of the model’s own. DeCAD with its own list reached an F1 of 0.521, with a precision of 56% and a recall of 54% [Wang et al. 2026h, Table 10]. With the findings of a separate classifier it reached 0.507, with 45% and 68% [Wang et al. 2026h, Table 10]. The two hardly differ in F1. By our estimate, however, the classifier brought about 1.9 times as many false findings.

**SelfCue** uses the internal states of the writer itself. A probe reads the findings from them, and they are placed before the text. The decoding was changed as well, so that the list has more weight. The F1 rose from 0.395 to 0.481 [Liang et al. 2026d, Table 1], and the AUROC of the reports from 0.739 [Liang et al. 2026d, Table 1] to 0.775, which is one third of the way to the probe . GREEN’s judge counted fewer false findings than in the reports of the starting model, 1.19 [Liang et al. 2026d, Table 8] instead of 1.47. The precision by the labels rose as well, from 51% [Liang et al. 2026d, Table 7] to 58%, with nearly the same number of stated findings [Liang et al. 2026d, Table 7]. This remedy is thus the exception in the table. The false findings fell through the list and not through the changed decoding, since the list alone gave 1.17 [Liang et al. 2026d, Table 8]. The result is also not the same for every writer. With MedGemma, the false findings fell from 1.46 to 0.83, and the missing ones rose from 3.56 [Liang et al. 2026d, Table 8] to 3.90 [Liang et al. 2026d, Table 8].

> **Calculation.** Share of the difference in AUROC that SelfCue closes: (0.775 − 0.739) ÷ (0.848 − 0.739) = 0.33

The size of the gains has to be seen beside the variation of the training. When the authors trained the starting model again on slightly fewer scans, with three random starts, its F1 was 0.424 instead of 0.395 [Liang et al. 2026d, Table 5]. The list alone reached 0.430 [Liang et al. 2026d, Table 5] there, hardly more than the starting model, and SelfCue with the changed decoding 0.489.

Decoding and speed of SelfCue

SelfCue makes the writer follow the findings that are placed before the text by comparing two calculations. The model determines the next word twice, once with the list of findings in its input and once without it. Let $\ell^{\text{with}}$ and $\ell^{\text{without}}$ be the scores of the words, called logits. The word is chosen from

$$
\tilde{\ell} = \ell^{\text{with}} + \alpha\,(\ell^{\text{with}} - \ell^{\text{without}}).
$$

Words that become more probable through the list are raised further. A usual sentence that is probable in both passes gains nothing. With $\alpha = 0$ the list acts only as an input, and the authors use 1.0 [Liang et al. 2026d, Section 5.1 Setup]. If the probe finds nothing, $\alpha$ is set to 0 [Liang et al. 2026d, Section 4.1 Self-cued decoding], since the contrast would otherwise reinforce the normal report. The principle comes from work on text, where the difference between a large and a small language model [Li et al. 2022b, Abstract] was used.

The list stood between two other results. With the list alone, the F1 was 0.430 [Liang et al. 2026d, Table 1], and the contrast brought it to 0.481. With the correct findings of the radiologist in place of the probe’s, it reached 0.869 [Liang et al. 2026d, Section 6 Discussion]. The limit is therefore the probe. The stronger contrast has a price. Findings that the probe had listed wrongly were written in 86% of the cases, instead of 61% without the change of the decoding [Liang et al. 2026d, Section 5.3 Ablations, ‘5.3.4 Sequence-level distillation’].

SelfCue is slow, because it calculates every word twice. The authors therefore let it write reports for the training scans and trained a further model on them, its student. The student reads only the image and reached 0.462 [Liang et al. 2026d, Table 1]. It wrote the reports of 1,564 scans in 71 seconds, whereas SelfCue, one report at a time, needed 6.3 hours [Liang et al. 2026d, Section 5.2 Main results]. A part of this difference comes from the programs used for the calculation and not from the method.

**To remember.** The changed decoding strengthens whatever stands in the list. Improve the list first, because a stronger contrast also writes its errors more often.

**To remember.** A writer repeats the findings that it receives, right or wrong. Judge its list of findings by the classifier. To see whether the writer uses the scan, keep the classifier’s text, remove or exchange the scan, and ask for what the list does not contain, such as the lobe.

### Corrections of a finished draft

This remedy leaves the writer as it is. A second program compares the draft with independent evidence and changes single sentences.

In one study, a language model proposed rules of the form “if this classifier exceeds this value and the draft does not mention the finding, add this sentence” (Liang et al. 2026e). A program tested the rules on 3,000 scans that were kept for development and retained those that improved the reports. The evidence came from three classifiers and from measurements on organ masks. The first drafts came from SelfCue’s *student*, a faster model that was trained on reports written by SelfCue. Their F1 rose by 0.115, with an interval from 0.105 to 0.126 [Liang et al. 2026e, Section 4.2 Main Results], from 0.462 to 0.577. For drafts of NV-Reason-CT, which were better from the start, it rose by 0.009 [Liang et al. 2026e, Section 4.2 Main Results], from 0.630 to 0.639.

In the 1,330 changed drafts of the first model, GREEN’s judge counted 1.71 false findings for each report instead of 1.22 [Liang et al. 2026e, Table 2] and 3.01 missing ones instead of 3.32 [Liang et al. 2026e, Table 2]. The labels show the same exchange. After the rules, the reports contained 1,148 more correct findings [Liang et al. 2026e, Table 10] and 873 more false ones [Liang et al. 2026e, Table 10], about three false ones for every four correct ones . The precision remained nearly the same, because the drafts had contained a similar mixture. GREEN fell slightly over all reports, from 0.505 to 0.498 [Liang et al. 2026e, Table 4].

> **Calculation.** Difference in findings after the rules, 1,330 changed reports: Right: 3,202 − 2,054 = 1,148. Wrong: 2,199 − 1,326 = 873; Wrong for each right one: 0.76

The classifier alone was better than the corrected report of the student. The best of the three had an F1 of 0.612 [Liang et al. 2026e, Table 11], against 0.577. For the 18 findings, the report added nothing to its own evidence. The drafts of NV-Reason-CT, by contrast, were better than this classifier before any correction.

Limits of the rules

Three further results show where such corrections fail and how they can be tuned.

- **Simple corrections harmed the good drafts.** For NV-Reason-CT, a language model that decided freely lowered the F1 to 0.571 [Liang et al. 2026e, Table 4], and thresholds on the classifiers lowered it to 0.601 [Liang et al. 2026e, Table 4]. Of the sentences that were removed from its drafts because of a classifier, 45.6% had been correct by the reference report [Liang et al. 2026e, Section 4.5 Quality Analysis]. This was judged by a language model and not by a radiologist.
- **The test was not untouched.** The authors state that they developed measurements and wording with the help of the test scans [Liang et al. 2026e, Section 4.1 Experimental Setup, ‘Development Protocol’].
- **The balance can be shifted.** When an added sentence had to be correct in at least 70% of the development cases instead of 50%, fewer reports were changed and GREEN no longer fell, while the gain in F1 shrank to 0.060 [Liang et al. 2026e, Table 5].

**To remember.** Check removed sentences separately from added ones. In the good drafts, nearly half of the removals deleted a correct statement.

**To remember.** Correct a weak draft with independent evidence, and be careful with a good one. A correction can only be as reliable as its evidence, so compare the result with the evidence alone.

### Preferences in training

This remedy trains the writer on pairs of reports and teaches it to prefer the more complete one. The writer of FORA receives a plan with findings of a classifier and evidence from the image (Er et al. 2026). After ordinary training it still left out 72.1% of the reference findings that its plan contained [Er et al. 2026, Section 2.4 Concept-guided generation improves CT report completeness]. The findings were in its input as text, so the loss arose in the writing alone. After the training on pairs, in which the worse report lacked a finding, denied one, or named a wrong side, the share was 40.8%.

The study tested this on 500 CT scans of several body regions from one hospital network. The recall rose from 25.5% to 53.1%, and the F1 from 0.385 to 0.592 [Er et al. 2026, Section 2.4 Concept-guided generation improves CT report completeness], both counted over all findings together. The precision is not given. By our calculation from the two values, it fell from about 79% to 67% . The reports also became longer, with 7.1 findings instead of 2.8 [Er et al. 2026, Section 2.4 Concept-guided generation improves CT report completeness]. By our estimate, about 2.2 of them were false, instead of 0.5 . The method and its risks belong to Lecture 4.2 §3.

> **Calculation.** Precision from recall and F1: Precision = F1 × recall ÷ (2 × recall − F1); Before: 0.385 × 0.255 ÷ 0.125 = 0.79. After: 0.592 × 0.531 ÷ 0.470 = 0.67

> **Calculation.** False findings for each report, FORA, calculated in two ways: Stated findings × (1 − precision): 2.8 × 0.215 = 0.6, and 7.1 × 0.331 = 2.4; Stated findings − recall × 9.6 findings in the reference: 0.4, and 2.0; Middle of both: about 0.5 and 2.2

**To remember.** Even findings that stand in the input as text can be left out. Compare the plan with the report before you search for the loss in the image.

### Fewer denied findings

The remedies above were judged by missing and false findings. One held study on CT shows what lowers the number of denied ones (§5). ConDiff decides before the writing which findings are to be stated, denied, or left out (Li et al. 2026b). With the same encoder and the same kind of writer, this plan lowered the false denials from 30.0 for each 100 reports [Li et al. 2026b, Table 18] to 20.5 [Li et al. 2026b, Table 18]. In a second kind of writer they fell from 42.5 [Li et al. 2026b, Table 18] to 19.4 [Li et al. 2026b, Table 18]. The pericardial effusion was an exception in a comparison with three earlier systems. ConDiff found 26.5% of the effusions, against at most 14.5% [Li et al. 2026b, Appendix E Additional Results, ‘Results per finding’], but denied them slightly more often, 5.3 times for each 100 reports against 4.3 to 4.9 [Li et al. 2026b, Appendix E Additional Results, ‘Results per finding’]. GREEN does not show the success of the plan reliably. It was 0.376 without and 0.496 with the plan in the first kind of writer, and 0.500 and 0.483 in the second.

The gain has the usual price. Two writers of the second kind without a plan, with different encoders, stated 3.8 and 2.9 positive findings for each report, ConDiff with the same encoders 6.8 and 5.0, and the authors write that the former made fewer false positive statements [Li et al. 2026b, Appendix E Additional Results, ‘AR generators without a plan’]. They do not print the number. The writer also follows its plan more than the visual tokens. In a test on 200 scans, it received the visual tokens of another patient together with the right plan, and 88.3% of the sections did not change [Li et al. 2026b, Appendix E Additional Results, ‘Dependence on the visual prefix’]. All of this was measured by the authors on their own system, with a program that reads the statements.

**To remember.** Silence can be better than a denial. A system that plans its report should be able to leave a finding out when the evidence is weak, and not only to state or deny it.

### Choice of a remedy

The studies used different starting models, and only DeCAD compared some of the remedies on the same model. The following order is therefore our own proposal, based on the measurements above.

1.  **Count identical reports and the recall of each finding.** If one text dominates, the writer has collapsed (§2). Corrections of single sentences can then bring in the findings of a classifier, but the rest of the text stays the same for every patient.
2.  **Test a probe or a classifier on the visual tokens.** If it misses the finding as well, a remedy that changes only the writing will not help. A separate classifier that reads the scan itself still may.
3.  **Choose by what may be changed.** With a finished model that cannot be trained, test the names of the findings in the prompt first. Corrections and a separate writer are the other possibilities. A model in training can be given a decision before the text.
4.  **Set the threshold for each finding** on scans that are not used for the final test, and state the cost that it assumes.
5.  **Report false, missing, denied, and misplaced findings side by side,** and place the F1 of the classifier beside that of the report.

**Running example.** For the constructed scan, a classifier with a lowered threshold for rare findings would probably list the fluid around the heart. It would list the same finding for many patients who do not have it: in the calculation of §3, for four false effusions to each correct one when both classes are weighted equally. In a draft that a radiologist checks, this may be acceptable. For a report that nobody checks, the costs are different, and the threshold would have to be chosen anew. The side of the pleural effusion is not secured by any of these steps, because the list names the finding only.

**To remember.** The right remedy depends on who reads the report next. State this before the threshold is chosen, since it decides how many false findings are acceptable for each one recovered.

## 7. Summary

- **Reports contain five kinds of error:** missing, false, and denied findings, wrong sides or places, and a wrong degree of certainty. The F1 of the 18 findings counts the first two correctly. In the reports of one system, a judge counted 3.45 missing and 1.47 false findings for each report (§1).
- **Template collapse is recognised by counting.** CT-CHAT wrote one normal report for 28.9% of 1,564 scans. Varied wording does not exclude the failure, since two systems with almost only unique reports wrote at most 30% of the most common findings and less than 10% of the rarest. The flat F1 with better encoders belongs to one set-up (§2).
- **A single threshold penalises rare findings.** With two bell curves and an AUROC of 0.85, a model that writes what is more likely than not states 72% of the nodules (45% of the scans) and 15% of the pericardial effusions (7%). This is our prediction under stated assumptions (§3).
- **The measurements answer different questions.** Systems without a remedy leave out rare findings more often, as predicted. The F1 of the answers of one model was 0.508 with the usual limit and 0.610 with a fitted limit for each finding, at equal ranking. After a training with weights it was 0.609 and 0.614. The measured loss of AUROC between probe and report is largest on average for the rarest findings, but frequent ones lose ranking as well. This last measurement does not test the threshold, because the prediction is for a plain yes or no and the measurement used graded probabilities (§4).
- **High recall in answers proves little by itself.** A model that always says yes reaches an F1 of about 0.31. The AUROC and a test with exchanged scans show whether the answers rest on the image (§4).
- **Label scores ignore denials and sides.** One study counted between 20 and 64 falsely denied findings per 100 reports, and on generated reports GREEN did not punish a denial more than silence (§5).
- **Remedies recover findings, and most of them add false ones.** Rules on a draft changed 1.22 false findings for each report to 1.71. A system with a classifier wrote about 3 false findings for each report by our calculation. Higher precision does not exclude this, since the reports also state more. SelfCue is an exception. In two studies, classifiers alone were ahead of generators without a remedy for nearly every finding, and in a third the best reports of the authors’ own system came close to a classifier (§6).

**To remember.** When you are given a new report generator, ask for four things: the share of identical reports, the recall of each finding, the number of false and denied findings, and the F1 of a classifier on the same scans.

## 8. Open questions

We searched the held papers. Other publications may have answered these questions.

- **Why is the gap only somewhat larger for rare findings?** The probe’s AUROC for each finding, together with the recall and precision of the reports for the same finding, would show whether the threshold explains it. The reports would have to be scored as plain yes or no, as the simple model assumes. The SelfCue study gives only the differences, with graded probabilities.
- **How large is the part of the threshold?** We found no study that lowers the threshold for each finding in a generator without any other change and scores its reports afterwards as plain yes or no. Lee and colleagues come closest and test the answers that precede the report.
- **How often do reports deny a present finding?** We found one study on CT that counts this, with labels made by a program. A count by radiologists is missing.
- **Do remedies change the side and the place?** Rules on a draft added wrong places. For the other remedies we found no comparison of sides before and after.
- **Do the remedies hold elsewhere?** Of the remedies in §6, one was compared with the same model without it on scans of a hospital that was not in the training. For the others, the evidence for the gain rests on the data on which they were developed, with three exceptions. The methods of DeCAD and ORGANIC-3D were also trained and tested on abdominal scans, ConDiff on a second collection of chest scans, with 362 for the test [Li et al. 2026b, Section 4.1 Experimental Settings, ‘Datasets’], and the training of FORA on chest radiographs [Er et al. 2026, Section 2.4 Concept-guided generation improves CT report completeness].
- **What do false findings cost the radiologist?** The held studies count them. We found none that measures how much time a radiologist needs to remove a false finding from a draft, or how often it is overlooked.

**To remember.** Two of these questions need no new model. Reports scored as plain yes or no for each finding, beside a probe, would test the explanation by the threshold, and radiologists could count the denied findings in existing reports.

## 9. Check yourself

**Explain**

1.  A model ranks scans with nodules and scans with pericardial effusions equally well. Why does it write the nodules much more often?
2.  Why is the F1 of the labels the same for “no pericardial effusion” and for a report without a word on the pericardium, although a radiologist would judge the two differently?
3.  In the calculation, a better ranking raises the recall of a rare finding far more than that of a common one. Why?

**Estimate**

4.  A hiatal hernia occurs in 13.9% of the scans. The AUROC is 0.85, so that $\delta = 1.47$. Calculate the threshold and the recall of a model that writes what is more likely than not.
5.  A finding occurs in 20% of the scans. Which precision and which F1 does a model reach that always says yes?
6.  A remedy raises the recall for a finding from 30% to 60%, and the precision remains at 50%. The finding is present in 100 of 1,000 scans. How many correct and how many false statements did the model write before and after?

**Diagnose**

7.  A system has a macro F1 of 0.18. Its reports are all different from each other, and a new encoder with a clearly better classifier does not change the F1. Which failure do you suspect, and which two tests do you carry out?
8.  A paper reports that its model answers questions with a recall of 88% and writes reports with a recall of 20%. It concludes that the model knows most findings and conceals them. What is missing?
9.  A writer that receives the findings of a classifier reaches an F1 of 0.60. What tells you whether it reads the scan?
10. After a training that is rewarded with GREEN, the recall for lymph nodes falls, GREEN rises, and more reports contain the sentence “no enlarged lymph nodes”. What may have happened?

**Decide**

11. A hospital uses a finished report generator that it cannot train. It omits rare findings. Radiologists check every draft. Which remedy do you propose, and what do you measure?
12. The same hospital considers sending normal reports to patients without a check by a radiologist. Would you use the same threshold?
13. A group has the choice between a system with an F1 of 0.50 at a precision of 58% and one with 0.50 at a precision of 42%. What else do you need to know?

Answers

1.  It writes a finding when its probability exceeds one half. The frequency enters into this probability. For the rare finding the odds before the image are 13.3 to 1 against it, for the nodule 1.2 to 1. Equal evidence in the image is enough for one and not for the other (§3).
2.  The labels record only what is stated as present, and a finding that is not mentioned counts as absent. The reader of a denial, however, has been told something wrong and probably has less reason to look again (§1, §5).
3.  A larger distance between the curves moves the centre of the right curve away from the left one and also reduces the weight of the frequency in the threshold. For a common finding this second part is small from the start (§3).
4.  Threshold: 1.47 ÷ 2 + ln(0.861 ÷ 0.139) ÷ 1.47 = 0.74 + 1.24 = 1.98. The centre of the right curve lies at 1.47, so the recall is 1 − Φ(0.51), about 30% (§3).
5.  The precision equals the frequency, 20%. The F1 is 2 × 0.2 ÷ 1.2 = 0.33 (§4).
6.  Before: 30 correct and 30 false statements. After: 60 correct and 60 false ones. Equal precision means that the false statements have doubled as well (§6).
7.  Template collapse with varied wording. Calculate the recall of each finding and compare the reports with typical normal ones. Then train the same encoder in another set-up, since a flat F1 can belong to the set-up (§2).
8.  The precision of the answers and the comparison with a model that always says yes. An AUROC of the answers and a test with the scan of another patient would show how much the answers depend on the image (§4).
9.  A test without the classifier’s text, a test without the image, and questions that the classifier’s list does not answer, such as the lobe. The F1 of the 18 findings can be the same with and without the image (§6).
10. The model may have learned to deny. On generated reports, GREEN did not score a false denial lower than silence. Count the denied findings separately and stop using this score alone as a reward (§5).
11. First name the findings in the prompt, which needs no training, and see how many false ones appear. Then correct the draft with an independent classifier, with a lowered threshold for the rare findings. Measure recovered, false, and denied findings for each report, wrong places, and the result of the classifier alone. Choose the thresholds on scans that are not used for the test (§6).
12. No. The threshold for the drafts accepts false findings, because someone removes them. For reports that nobody checks, the costs of both errors are different, and the held studies do not contain a test of this use. The question also needs a clinical study and not only a score (§3, §6).
13. The recall of both, for each finding, and the use. The first system misses more and invents less. Which is better depends on who reads the report next, and on whether the missed findings are the rare ones (§1, §6).

## 10. Limits of the evidence

- **One data set.** Almost all results come from the validation scans of CT-RATE, with 18 findings. Several methods chose their settings on the same scans, among them SelfCue, and the authors of the rules inspected them during the development.
- **Labels of a program.** The findings of the generated and of the reference report are read by RadBERT. The ranking of the probe in the SelfCue study was also measured against such labels. What the radiologist did not write counts as absent.
- **Judges that are models.** The counts of false and missing findings for each report come from GREEN, a language model. In the study of the rules, a language model also judged the single corrections.
- **Authors and their own methods.** Every remedy was tested by those who developed it. Most results rest on one training. In the SelfCue study, a new training of the starting model alone moved its F1 by 0.03.
- **Calculated values.** Recall and precision in §3 follow from assumed curves. The numbers of false findings for CLarGen, DeCAD, and FORA, and all factors in the table of §6 are our calculations from printed averages. The factors are rough, above all for models with a very low recall.
- **No patients.** None of the studies measured what an error in a report caused.

The lecture does not treat the reward in reinforcement learning (see Lecture 4.2), report writers that use external programs (see Lecture 4.3), or the comparison of scores with the judgement of radiologists (see Lecture 4.4).

One model with four published F1 values

The published values of CT2Rep, an early report generator for chest CT, differ so much that F1 values from two papers must not be compared with each other. Its authors reported an F1 of 0.534 [Hamamci et al. 2024a, Table 1], measured with a labelling program of their own. The authors of CT-AGRG trained the model again and obtained 0.367 [Piazza et al. 2024, Table 1] on CT-RATE. The table of DCP-PD gives 0.160 [Wang et al. 2026a, Table 4], taken from a further paper, and that of ConDiff 0.139 [Li et al. 2026b, Table 1], also taken over from another one. The table of ConDiff also uses another average, weighted by the number of scans with each finding [Li et al. 2026b, Appendix E Additional Results, ‘Results per finding’]. The labelling program, the training, the version of the data, and the average differ. The word “F1” remains the same.

**To remember.** Compare a system only with values that were measured in the same evaluation. A number that a paper took over from another belongs to the protocol of that other paper.

Table of evidence

| Result                                                                           | Source                                                                              | Kind of evidence                                                 | Cases and conditions                                                                                                                                                                                          |
|:---------------------------------------------------------------------------------|:------------------------------------------------------------------------------------|:-----------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| AUROC 0.848 in the states, 0.739 in the reports, and differences for 18 findings | SelfCue (Liang et al. 2026d)                                                        | preprint, own system                                             | CT-RATE validation, 1,564 scans, or 2,987 volumes for the second encoder, labels of a program                                                                                                                 |
| F1 0.581 of a probe, 0.432 of the reports                                        | VoxelFM (Moreno-Aguado et al. 2026), the probe as quoted in (Myronenko et al. 2026) | preprints, own encoder                                           | 3,039 volumes of CT-RATE, findings in the reports read by a language model                                                                                                                                    |
| Recall 72% and 15%                                                               | our calculation                                                                     | calculated                                                       | normal curves, AUROC 0.85, probability of one half as the limit                                                                                                                                               |
| Rank correlations −0.17 to −0.30                                                 | our calculation from Table 9 of SelfCue                                             | calculated                                                       | 18 findings, three generators with the same findings                                                                                                                                                          |
| One report for 28.9% of the scans, F1 0.184 to 0.193 with three encoders         | CLarGen (Maye-Lasserre et al. 2026)                                                 | preprint, systems of other groups, trained or run by the authors | 1,564 scans of CT-RATE                                                                                                                                                                                        |
| Lead of CLarGen with four labelling programs, 0.280 to 0.323                     | CLarGen (Maye-Lasserre et al. 2026)                                                 | preprint, own system                                             | values close to those on the full test set [Maye-Lasserre et al. 2026, Section 5.5 Robustness to Label Extractors], number of reports not given there, 60 reference reports for the agreement of the programs |
| F1 0.542, 0.539, 0.505, and 0.592                                                | Lee et al. (Lee et al. 2026)                                                        | preprint, own system                                             | 3,002 volumes of 1,304 patients, one training each from the same state                                                                                                                                        |
| F1 of the answers 0.508 and 0.609, with fitted thresholds 0.610 and 0.614        | Lee et al. (Lee et al. 2026)                                                        | preprint, own system                                             | the same volumes, thresholds fitted on other patients                                                                                                                                                         |
| F1 0.393 of the reports, 0.476 and 0.603 of the readout                          | Lee et al. (Lee et al. 2026)                                                        | preprint, own system                                             | the same volumes, thresholds fitted on other patients of the validation set                                                                                                                                   |
| Answers and reports of five models, also with the findings in the prompt         | DeCAD (Wang et al. 2026h)                                                           | preprint, five published models                                  | CT-RATE, 18 findings                                                                                                                                                                                          |
| List of findings before the report: F1 0.535 and 0.591                           | ULTRA (Yu et al. 2026)                                                              | preprint, own system                                             | 3,039 volumes of CT-RATE, frozen encoder                                                                                                                                                                      |
| List of findings before the report: F1 0.198 and 0.568, then 0.109 and 0.377     | ORGANIC-3D (Liu et al. 2026b)                                                       | preprint, own system                                             | 3,002 volumes of CT-RATE, then 5,109 abdominal scans, one value for each version, no precision or recall                                                                                                      |
| 20.5 to 64.2 false negations per 100 reports                                     | ConDiff (Li et al. 2026b)                                                           | preprint, own system and three others                            | 1,564 validation scans, statements read by a program                                                                                                                                                          |
| False denials 30.0 and 20.5, and 42.5 and 19.4, for each 100 reports             | ConDiff (Li et al. 2026b)                                                           | preprint, own system                                             | the same encoder with and without a plan                                                                                                                                                                      |
| GREEN higher by 0.010 for a false negation                                       | ConDiff (Li et al. 2026b)                                                           | preprint, regression                                             | 7,820 reports of five systems, interval 0.002 to 0.020. Over 14 systems 0.006, −0.001 to 0.013                                                                                                                |
| Error of stated confidence 0.642 and 0.106                                       | ConRad (Bani-Harouni et al. 2026)                                                   | preprint, own system                                             | chest radiographs of MIMIC-CXR                                                                                                                                                                                |
| Calibration error 0.0003                                                         | FORA (Er et al. 2026)                                                               | preprint, own classifier                                         | 900 findings on CT, scans of one hospital network that were held back                                                                                                                                         |
| F1 0.440, 0.530, and 0.603, then 0.395, 0.477, and 0.503                         | DCP-PD (Wang et al. 2026a)                                                          | preprint, own system                                             | 3,039 volumes of CT-RATE, then RAD-ChestCT with 16 of the findings, one training each                                                                                                                         |
| F1 0.462 and 0.577, false findings 1.22 and 1.71                                 | rules on drafts (Liang et al. 2026e)                                                | preprint, own method                                             | 1,564 scans of CT-RATE, 1,330 of them changed, scans inspected during the development                                                                                                                         |
| Findings of the plan left out: 72.1% and 40.8%                                   | FORA (Er et al. 2026)                                                               | preprint, own system                                             | 500 CT scans for validation, several body regions                                                                                                                                                             |

**To remember.** Before you use a number from this lecture, look up whether it was measured on reports, on answers, or on a classifier, and by whom.

## Further reading

- Liang et al. (2026): SelfCue, with the measurement of the gap for 18 findings in its Table 9 (Liang et al. 2026d).
- Lee et al. (2026): on decisions before the text, with separate tests of the answers and of the weights (Lee et al. 2026).
- Maye-Lasserre et al. (2026): CLarGen, for the counts behind template collapse (Maye-Lasserre et al. 2026).
- Wang et al. (2026): DeCAD, on the difference between answers and reports, with the controls for a constant yes and for exchanged scans (Wang et al. 2026h).
- Li et al. (2026): ConDiff, on denied findings and on the reaction of scores to them (Li et al. 2026b).
- Wang et al. (2026): DCP-PD, on writers that copy the findings of a classifier (Wang et al. 2026a).
- Liang et al. (2026): on rules that correct a draft (Liang et al. 2026e).
- Lipton et al. (2014): on the threshold with the highest F1 (Lipton et al. 2014).
- Li et al. (2022): on the contrast between two language models in decoding (Li et al. 2022b).
- Guo et al. (2017): on the calibration of neural networks (Guo et al. 2017).

## References

- Bani-Harouni et al. 2026. Calibrated Confidence Expression for Radiology Report Generation. https://arxiv.org/abs/2603.29492
- Buess et al. 2026 (POLAR). POLAR: Polarity-Aware and Anatomy-Conditioned Radiology Report Evaluation. https://aclanthology.org/2026.emnlp-main.2675.pdf
- Bumgardner et al. 2026. Curriculum-Driven 3D CT Report Generation via Language-Free Visual Grafting and Zone-Constrained Compression. https://arxiv.org/abs/2603.23308
- Er et al. 2026. Reliable and grounded reporting of any computed tomography scan with FORA. https://arxiv.org/abs/2611.32823
- Guo et al. 2017. On Calibration of Modern Neural Networks. https://arxiv.org/abs/1706.04599
- Hamamci et al. 2024a. CT2Rep: Automated Radiology Report Generation for 3D Medical Imaging. https://arxiv.org/abs/2403.06801
- Hamamci et al. 2024b. Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography. https://arxiv.org/abs/2403.17834
- Lee et al. 2026. Closing the Perception-Report Gap in Chest CT Reporting through Autoregressive Finding Decisions. https://arxiv.org/abs/2611.36668
- Li et al. 2022b. Contrastive Decoding: Open-ended Text Generation as Optimization. https://arxiv.org/abs/2210.15097
- Li et al. 2026b. Positive, Negative, or Unmentioned: Constrained 3D CT Report Generation via Masked Diffusion. https://arxiv.org/abs/2611.38834
- Liang et al. 2026d. SelfCue: Making a 3D CT Report Generator Say What It Already Knows. https://arxiv.org/abs/2609.31788
- Liang et al. 2026e. Learning a Rule Bank to Revise 3D CT Reports with Independent Evidence. https://arxiv.org/abs/2611.28281
- Lin et al. 2017. Focal Loss for Dense Object Detection. https://arxiv.org/abs/1708.02002
- Lipton et al. 2014. Thresholding Classifiers to Maximize F1 Score. https://arxiv.org/abs/1402.1892
- Liu et al. 2026b. ORGANIC3D: Grounding 3D CT Vision Language Models in Organ Level Image Text Coupling. https://arxiv.org/abs/2611.23529
- Maye-Lasserre et al. 2026. Generating Reports or Repeating Templates? Measuring and Mitigating Template Collapse in 3D CT Report Generation. https://arxiv.org/abs/2605.30984
- Moreno-Aguado et al. 2026. Learning Robust Visual Features in Computed Tomography Enables Efficient Transfer Learning for Clinical Tasks. https://arxiv.org/abs/2604.04133
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Ostmeier et al. 2024. GREEN: Generative Radiology Report Evaluation and Error Notation. https://arxiv.org/abs/2405.03595
- Piazza et al. 2024. CT-AGRG: Automated Abnormality-Guided Report Generation from 3D Chest CT Volumes. https://arxiv.org/abs/2408.11965
- Wang et al. 2026a. Enhancing Fine-Grained Spatial Grounding in 3D CT Report Generation via Discriminative Guidance. https://arxiv.org/abs/2604.10437
- Wang et al. 2026h. Decompose and Describe: Narrowing the Diagnosis-to-Report Gap in 3D CT Report Generation. https://arxiv.org/abs/2611.30458
- Yu et al. 2026. ULTRA: A Unified Lifted Transformer for 3D CT Vision-Language Pretraining with 2D X-rays. https://arxiv.org/abs/2612.00288
