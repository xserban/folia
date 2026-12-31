# Evaluation of Generated Reports

Source: https://xserban.github.io/folia/ct-vlm/posts/p4-4-evaluation/ · Version 0.27 (2026-12-28) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Buess et al. 2026 (POLAR), Section 3.1 Multi-Modal Data Sources], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how generated reports on chest CT are scored, which errors each kind of score misses, how well the scores agree with radiologists, and what remains of them without the scan. The lecture assumes Lecture 1.3 on labels, F1, and uncertainty, and Lecture 3.3 on the errors of reports.*

## Introduction

A program has written a report on a chest CT. A radiologist wrote one for the same scan before. How good is the new report? A person who knows the subject reads both and answers in a few minutes. A study with 3,000 scans and ten models cannot be read in this way, so a *metric* takes the place of the reader. It compares the two texts and returns a number.

Each metric looks at something different. One counts common words, another compares lists of findings, and a third asks a language model for the errors. The number therefore says how similar two reports are in one respect. Whether this respect matters to a patient is a separate question, and so is whether the program looked at the scan at all. In one study a common score kept nine tenths of its value when the program received the scan of a wrong patient, and more than half of the questions in a test on CT were answered without any scan.

Three questions follow.

- Which errors does a metric see, and which does it miss?
- Does it agree with radiologists when it has to choose between two reports for the same CT?
- How high is the score of a system that does not see the scan?

**Running example.** The constructed scan of this series shows a nodule of 6 mm in the right lower lobe, calcium in the coronary arteries, a small pleural effusion on the left, and a small pericardial effusion. Five candidate reports are written for it. One is correct in other words, one places the pleural effusion on the wrong side, one denies the pericardial effusion, one calls everything normal, and one names the nodule only and adds normal sentences. Each metric puts the five in an order. Which of these orders would a radiologist accept?

**Outline.** The background explains what a reference is and which programs read reports. §1 scores the five candidates by hand with four metrics. This is the main calculation. §2 to §4 treat the three families of metrics one by one: overlap of words, comparison of findings, and language models as judges. §3 also contains the published F1 values on CT-RATE and shows why they can rarely be compared. §5 asks how well metrics agree with radiologists, and §6 what a score is worth without the scan. §7 ends with a list of what a small group should report. The statistics of a comparison are explained in Lecture 1.3, and trials before use in a hospital in Lecture 5.2.

**To remember.** Read every score of a report as an answer to a narrow question. Before you compare two systems, write this question down in one sentence, for example “how many of 18 findings are named as in the reference?”.

## Background

**In short.** The metrics of §1 to §5 compare a generated report with the report of one radiologist, and none of them opens the scan. To compare the content, a program called the labeller reads the findings from both reports. The F1 that results depends on the labeller, on the kind of average, and on the list of scans.

### Reference and candidate

The report of the radiologist is called the *reference*, and the generated one the *candidate*. All metrics of §1 to §5 compare these two texts. None of them opens the scan. If the radiologist did not mention a finding, a program that sees and names it is marked as wrong. If the radiologist made an error, a program that repeats it is marked as right. A metric thus measures agreement with one report by one person.

Reports on CT are a difficult case. Those of CT-RATE are described as having longer descriptions, more detail, and more complex anatomy [Buess et al. 2026 (POLAR), Section 3.1 Multi-Modal Data Sources] than the relatively short reports [Buess et al. 2026 (POLAR), Section 3.1 Multi-Modal Data Sources] on chest radiographs, the plain X-ray images for which most metrics were made. Much of a CT report consists of normal statements such as “No consolidation is seen.” (Consolidation is lung tissue whose air is replaced by fluid or cells, as in pneumonia.) Two reports can agree in twenty normal sentences and differ in the one that matters.

**To remember.** A metric can only be as complete as the reference. When a system seems to invent findings, let a radiologist look at some of these scans before you call the findings false.

### Programs that read reports

To compare the content, a program first has to extract it. The usual one for chest CT is RadBERT, a language model that was trained on reports and adapted by the makers of CT-RATE. It returns yes or no for 18 findings (see Lecture 1.3 §1). It is applied to the candidate, and its answers are compared with the labels of the reference. The reader of the reports, whatever its kind, is called the labeller.

The comparison gives a precision, a recall, and their combination F1 for each finding (see Lecture 1.3, background). Four averages are in use, and they differ widely for the same reports.

- **Macro F1** is the mean of the F1 values of the findings. A rare finding counts as much as a frequent one.
- **Micro F1** counts the decisions on all findings together, so that frequent findings dominate.
- **Weighted by frequency** means that the F1 of each finding enters the mean with the number of scans that show it.
- **F1 of both classes** also rewards correct statements that a finding is absent. It is much higher (see Lecture 1.3 §3).

**To remember.** An F1 for reports depends on at least three things: the labeller, the average, and the list of scans. If one of them is missing in a paper, its value cannot be placed beside another.

## 1. Five candidate reports

**In short.** One scan with four findings, one reference, and five candidates show what each metric sees. The overlap of words prefers two reports with a serious error to a correct report in other words, and even the entirely normal report beats the correct one. The F1 of the findings does not notice the wrong side. A formula that counts matches and errors notices the wrong side and the denial, but it gives credit for normal sentences.

### The reports

**The reference.** “A 6 mm nodule is seen in the right lower lobe. Coronary artery calcifications are present. There is a small left pleural effusion. A small pericardial effusion is noted. The heart size is normal. No consolidation is seen.”

It contains the four findings of the constructed scan and two normal statements. All texts here are written by us.

| Candidate      | Text, where it differs from the reference                                                                                                                                                                                            | Serious errors |
|:---------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------:|
| A, other words | “Right lower lobe: 6 mm pulmonary nodule. Calcified plaques in the coronary arteries. Minimal fluid in the left pleural space. Thin rim of pericardial fluid. Cardiac dimensions within normal limits. Lungs without consolidation.” |              0 |
| B, wrong side  | “There is a small **right** pleural effusion.” The rest is unchanged.                                                                                                                                                                |              1 |
| C, denial      | “**No** pericardial effusion is noted.” The rest is unchanged.                                                                                                                                                                       |              1 |
| D, all normal  | “No pulmonary nodule is seen. The coronary arteries are unremarkable. No pleural or pericardial effusion. The heart size is normal. No consolidation is seen.”                                                                       |              4 |
| E, one finding | The nodule and both normal statements as in the reference, then “The aorta is normal in calibre. The trachea and main bronchi are patent. No mediastinal lymphadenopathy.”                                                           |              3 |

Mediastinal lymphadenopathy means enlarged lymph nodes in the centre of the chest, which can be a sign of infection or of cancer. The last column is our count. Each finding that is missing, denied, or on the wrong side counts once. No radiologist has checked this count or the order that follows from it. By this count the order is A, then B and C, then E, then D.

B is a serious error although a single word changed. A drain that is placed on the side named in the report would be placed on the wrong side. C is of a similar kind: fluid around the heart can hinder its filling, and a denial tells the next physician that somebody has looked and found nothing (see Lecture 3.3 §5).

**To remember.** Build such a set for your own reports before you choose a metric: a paraphrase, a wrong side, a denial, a normal report, and one with a single finding. Add a report with an invented finding, which is missing among our five. A few short texts show much of what a metric cannot see.

### Scoring by hand

**Overlap of words.** Take the changed sentence of B alone. “There is a small right pleural effusion” has seven words, and six of them stand in the same order in the reference. The share is 0.86 . In the whole report, 37 of 38 words are common, and ROUGE-L is 0.97 . The longer the report, the less a wrong word weighs.

> **Calculation.** One wrong word in a sentence: Seven words, six of them in common and in the same order; 6 ÷ 7 = 0.86

> **Calculation.** ROUGE-L of candidate B: Longest common sequence: 37 words. Both reports have 38 words; Precision 37 ÷ 38, recall 37 ÷ 38; 2 × 37 ÷ (38 + 38) = 0.97

Candidate A says the same as the reference and shares a sequence of only 11 words with it. Its ROUGE-L is 0.31 . BLEU-4 also counts sequences of two, three, and four words. For B it is 0.93 . A has no sequence of four words in common with the reference, and its BLEU-4 is 0.05 .

> **Calculation.** ROUGE-L of candidate A: Longest common sequence: 11 words. A has 33 words, the reference 38; 2 × 11 ÷ (33 + 38) = 0.31

> **Calculation.** BLEU-4 of candidate B: Words 37 of 38, pairs 35 of 37, triples 33 of 36, sequences of four 31 of 35; Fourth root of 0.974 × 0.946 × 0.917 × 0.886 = 0.93; Equal length, so no penalty

> **Calculation.** BLEU-4 of candidate A: Words 15 of 33, pairs 5 of 32, triples 1 of 31, sequences of four 0 of 30, counted as 0.1; Fourth root of 0.455 × 0.156 × 0.032 × 0.0033 = 0.053; Penalty for 33 in place of 38 words: e^(1 − 38 ÷ 33) = 0.86; 0.053 × 0.86 = 0.05

**F1 of the findings.** The reference has four findings, and only their presence is compared. A and B name all four and reach 1.00. B is not marked down, because the label “pleural effusion” has no side. C names three of four and reaches 0.86 , exactly as if it had left out the effusion without a word. E reaches 0.40 and D zero.

> **Calculation.** F1 of candidate C: 3 findings in common, 3 named, 4 in the reference; 2 × 3 ÷ (3 + 4) = 0.86

> **Calculation.** F1 of candidate E: 1 finding in common, 1 named, 4 in the reference; 2 × 1 ÷ (1 + 4) = 0.40

**Matches and errors.** The metric GREEN divides the number of matched findings by the sum of matched findings and serious errors [Ostmeier et al. 2024, Section 3.2 GREEN Score]. In GREEN itself, a trained language model makes these counts. We apply only its formula, with counts made by hand, so the values below are not verdicts of GREEN. The two normal statements are counted as matches. B then has five matches and one error, which gives 0.83 . D has no correct finding and reaches 0.33 with its two normal statements . E reaches 0.50 .

> **Calculation.** GREEN’s formula for candidate B, counted by hand: Matches: 3 findings and 2 normal statements. Errors: 1; 5 ÷ (5 + 1) = 0.83

> **Calculation.** GREEN’s formula for candidate D, counted by hand: Matches: 2 normal statements. Errors: 4; 2 ÷ (2 + 4) = 0.33; Without normal statements: 0

> **Calculation.** GREEN’s formula for candidate E, counted by hand: Matches: 1 finding and 2 normal statements. Errors: 3; 3 ÷ (3 + 3) = 0.50; Without normal statements: 1 ÷ 4 = 0.25

| Candidate      | BLEU-4 | ROUGE-L | F1 of the findings | GREEN’s formula, by hand |
|:---------------|-------:|--------:|-------------------:|-------------------------:|
| A, other words |   0.05 |    0.31 |               1.00 |                     1.00 |
| B, wrong side  |   0.93 |    0.97 |               1.00 |                     0.83 |
| C, denial      |   0.90 |    0.96 |               0.86 |                     0.83 |
| D, all normal  |   0.25 |    0.58 |               0.00 |                     0.33 |
| E, one finding |   0.47 |    0.54 |               0.40 |                     0.50 |

The columns are the four metrics, each from 0 to 1. Both scores for words put the only correct report last. ROUGE-L even places D, which denies every finding, before E. The F1 puts D last and A first, together with B. Only the last column gives the order of our count. This is no independent success, because the formula contains the same count of errors.

**Figure 1.** The same five reports in four orders. Each bar is a score from 0 to 1. *Try:* choose a report to read it, with the words underlined that do not belong to the longest common sequence. Then stop counting normal statements, and every report except A falls, D to zero. *Simplified:* our own programs and hand-made rules, not the published ones, and the last column uses GREEN’s formula without its language model.

The values depend on choices. We write all words in small letters and drop punctuation. Without the 0.1 for missing sequences, BLEU-4 of A would be zero. The errors have equal weight in the last column, although a radiologist might judge a missed nodule of 6 mm and a missed effusion around the heart differently.

**To remember.** Look at the order that a metric produces and not only at its value. A value of 0.97 for a report with a serious error is no exception here. It follows from counting words in a long text.

## 2. Overlap of words

**In short.** BLEU, ROUGE, and METEOR come from machine translation and from summaries. They reward the wording of the reference. On CT reports this was tested directly: reports with inserted errors received much higher values than faithful paraphrases. BERTScore, which compares meanings of words, failed the same test by a smaller margin. Such scores can show that a system writes in the style of a hospital, and little more.

### Definitions

Three metrics appear in nearly every paper on generated reports.

- **BLEU** asks which share of the short word sequences of the candidate also stands in the reference. BLEU-4 uses sequences of one to four words and takes the geometric mean of the four shares, multiplied by a penalty for short texts [Wikipedia, BLEU, Final formula]. A repeated word counts at most as often as it occurs in the reference.
- **ROUGE-L** looks for the longest common sequence of words [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.4 Evaluation protocol’]. The words must have the same order, and other words may stand between them. Its share in the candidate and its share in the reference are combined like precision and recall (Wang et al. 2026b).
- **METEOR** matches single words and also accepts the same word stem or a synonym [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.4 Evaluation protocol’]. A penalty applies if the matched words lie in many pieces.

(The original papers on the three metrics (Papineni et al. 2002 (BLEU)) (Lin 2004 (ROUGE)) (Banerjee and Lavie 2005 (METEOR)) were not available to us in full. The definitions follow the encyclopaedia article on BLEU and the methods of a CT paper, Astra.)

None of them knows that “left” and “right” differ more than “small” and “minimal”, or that “No” at the beginning turns a sentence round. A synonym from a general dictionary helps METEOR little with “calcified plaques” and “calcifications” either, if the dictionary does not hold the pair.

**BERTScore** replaces equal words by similar ones. A language model gives each word a vector that depends on its sentence. Each word of one text is paired with the most similar word of the other [Zhang et al. 2019, Section 3 BERTScore, ‘BERTScore’], and the similarities are averaged. Its values lie in a narrow range [Zhang et al. 2019, Section 3 BERTScore, ‘Baseline Rescaling’], so a BERTScore of 0.88 may belong to a poor report. Its authors propose a rescaling against this [Zhang et al. 2019, Section 3 BERTScore, ‘Baseline Rescaling’], and rescaled and plain values cannot be compared.

**To remember.** The number after BLEU and the letter after ROUGE belong to the result. Also check whether BLEU was calculated for each report or for the whole collection, because programs differ in this.

### Paraphrases and inserted errors

Candidates A and B were written to make a point. The authors of CT-FineBench did the same on a large scale (Yuan et al. 2026a). A language model rewrote reference reports in other words while preserving all clinical facts [Yuan et al. 2026a, Section 5.2 Main Results on Baseline Models, ‘Paraphrased Report’]. In a second version it inserted errors into the references, such as a wrong place or size [Yuan et al. 2026a, Section 5.2 Main Results on Baseline Models, ‘Adversarial Report’]. Errors of negation, such as the denial of a finding that is present, were left out on purpose [Yuan et al. 2026a, Section 5.2 Main Results on Baseline Models, ‘Adversarial Report’]. A metric for correctness should give the paraphrase the higher value.

| Metric       |      Chest CT, CT-RATE: paraphrase |                        with errors | Abdominal CT, Merlin data set: paraphrase |                        with errors |
|:-------------|-----------------------------------:|-----------------------------------:|------------------------------------------:|-----------------------------------:|
| BLEU-2       | 0.280 [Yuan et al. 2026a, Table 3] | 0.700 [Yuan et al. 2026a, Table 3] |        0.298 [Yuan et al. 2026a, Table 3] | 0.605 [Yuan et al. 2026a, Table 3] |
| ROUGE-L      |                              0.343 |                              0.753 |                                     0.423 |                              0.701 |
| BERTScore    |                              0.895 |                              0.950 |                                     0.882 |                              0.933 |
| RadGraph F1  |                              0.222 |                              0.429 |                                     0.533 |                              0.634 |
| RaTEScore    |                              0.773 |                              0.762 |                                     0.812 |                              0.800 |
| GREEN        |                              0.561 |                              0.192 |                                     0.176 |                              0.013 |
| CT-FineBench |                              0.745 |                              0.391 |                                     0.869 |                              0.456 |

The first four rows prefer the reports with errors on both data sets. RaTEScore hardly distinguishes the two versions. GREEN and CT-FineBench, the authors’ own metric, prefer the paraphrase. The last four metrics are explained in §3 and §4.

GREEN shows a second weakness here. A faithful paraphrase should come close to 1, and it received 0.561 on chest reports and 0.176 on abdominal ones. The reports of the Merlin model, with all their errors, received 0.302 on the same abdominal data [Yuan et al. 2026a, Table 3]. The authors speak of unstable performance, relatively good on CT-RATE and struggling on the Merlin data set [Yuan et al. 2026a, Section 5.2 Main Results on Baseline Models, ‘Paraphrased Report’].

The test has limits. A language model wrote both versions, and the text does not say that radiologists checked them. The paraphrases change many words and the errors few, which is the worst case for a comparison of words. It is still the case that a metric of correctness has to master.

**To remember.** Paraphrase twenty of your references and score them. The mean shows roughly what a correct report in another style receives, and it is often far below 1. It is no upper limit, because a system that imitates the style of the references can score higher in spite of errors.

### Style and content

A second experiment separates style from content in the reports of a trained model (Lee et al. 2026). CT-RATE’s references follow several standard layouts. The authors told their model which layout the reference had, and changed nothing in its decisions on the findings. They could do this for 1,922 of the 3,039 volumes [Lee et al. 2026, Section 5 Finding Recovery and Reference-Template Agreement, ‘Supplying reference-templat…], and the values below are for all. BLEU-4 rose from 0.263 to 0.392 and ROUGE-L from 0.383 to 0.500, while the macro F1 stayed at 0.624 [Lee et al. 2026, Table 5]. In a related model they supplied the correct list of findings. The macro F1 rose from 0.540 to 0.959, and ROUGE-L only from 0.357 to 0.381 [Lee et al. 2026, Table 5]. For ROUGE-L, the right layout was thus worth about five times as much as the right findings .

> **Calculation.** Gain of ROUGE-L by layout and by findings: Layout: 0.500 − 0.383 = 0.117; Findings: 0.381 − 0.357 = 0.024; 0.117 ÷ 0.024 = 4.9

The same is seen across systems. The authors of COLIPRI let one small language model, trained on the chest scans of CT-RATE [Wald et al. 2025b, Appendix 0.C Evaluation details, ‘0.C.4 Report generation’], write reports from nine encoders. The macro F1 ran from 0.143 to 0.449 [Wald et al. 2025b, Table 0.D.2], and ROUGE-L only from 0.524 to 0.552 [Wald et al. 2025b, Table 0.D.2]. For the models that the authors of CLarGen compared, a higher ROUGE-L or BLEU-4 went together with a lower F1 of the findings [Maye-Lasserre et al. 2026, Table in A.5 Additional Quantitative Analysis on Template Collapse, ‘A.5.1 Dominant Templ…]. There were only a few models, so the size of this relation means little.

**To remember.** A loss in BLEU or ROUGE-L alone is no reason to reject a new model, and a gain alone is no reason to accept it. If you report them, call them measures of style.

## 3. Labels and entities

**In short.** A labeller turns both reports into lists of findings, and an F1 compares the lists. This ignores wording and sees omissions and inventions. It does not see side, size, or the difference between silence and denial. Published values of the macro F1 on CT-RATE run up to 0.64, but they differ in the average, the scans, the additional inputs, and the team that measured. One released model has six values between 0.57 and 0.63.

### What a list of findings contains

The F1 of the findings is the most important metric for chest CT at present. In papers it is often called *clinical efficacy F1* or CE-F1. It has four blind spots.

- **Attributes.** The label “lung nodule” is the same for 6 and 30 mm and for either lung.
- **Denials.** The labeller treats a finding that is not mentioned as absent [Hamamci et al. 2025b, Section 2.1 CRG Score: A Distribution-Aware Metric], so silence and denial are equal. In one study the authors edited 504 of 1,564 reference reports, once by leaving a finding out and once by denying it. The F1 of all 1,564, weighted by the frequency of the findings, was 0.937 in both cases [Li et al. 2026b, Table 15].
- **Findings outside the list.** The 18 findings contain no fracture and no aneurysm of the aorta, a widening that can rupture. A report that misses one loses nothing.
- **The end of long reports.** RadBERT reads at most 512 tokens. For one system with very long reports it saw only 34% of the text [Li et al. 2026b, Appendix E Additional Results, ‘CE-F1 truncation’].

The labeller itself is a smaller problem than one might expect. The authors of CLarGen repeated the comparison of two systems with four labellers. The advantage of their own system lay between 0.28 and 0.32 each time [Maye-Lasserre et al. 2026, Section 5.5 Robustness to Label Extractors]. The value of the weaker system, CT-CHAT, still moved from 0.172 to 0.222 [Maye-Lasserre et al. 2026, Table 3]. In this comparison the large difference survived the change of the labeller. A small one might not have.

The *CRG score* is a further way to combine the same counts (Hamamci et al. 2025b). It weights found and missed findings by the share of positive labels among all labels [Hamamci et al. 2025b, Section 2.1 CRG Score: A Distribution-Aware Metric], the same for each finding, and gives a report without any finding and one with all findings the same value, one third [Hamamci et al. 2025b, Section 2.2 Final Metric: Normalized CRG Score]. This fixed lowest useful value is its main advantage. CT-CHAT, with 0.368, is close to it.

**To remember.** Count wrong sides, wrong sizes, and denied findings separately, because no F1 of labels contains them. For the constructed scan, B would otherwise pass as a perfect report.

### Entities, relations, and questions

Several metrics try to see more than presence.

**RadGraph F1** extracts the medical terms of both reports and the relations between them, for example “nodule, located at, lower lobe”. It then compares the two sets. **RaTEScore** also extracts terms, divided into five types, among them denied findings [Zhao et al. 2024, Section 2.2 Medical Named Entity Recognition], and compares them by the similarity of their meaning. Synonyms therefore count as equal (Zhao et al. 2024). In the test of §2 the first still preferred the reports with errors, and the second was undecided.

**Questions about attributes** go further. For CT-FineBench, a language model turned each reference into questions such as “Where is the nodule?” and “How large is it?”. Another run of a language model answers them from the candidate alone. Each answer earns 0, 0.5, or 1, and an attribute that is not mentioned earns 0 [Yuan et al. 2026a, Section 3.3 Evaluation Procedure, ‘Answer Comparison’]. Questions come from the reference only, so an invented finding costs nothing (Yuan et al. 2026a). AtomiMed asks in both directions [Wang et al. 2026c, Section 2.2 Agentic Cross-Validated Assessment] and also sees inventions.

**Nine questions for the constructed scan.** We ask whether each of the four findings is present, and for the lobe and size of the nodule, the side and size of the pleural effusion, and the size of the pericardial effusion. “Minimal” and “thin rim” are accepted as small. A answers all nine correctly. B fails one, the side, and reaches 0.89. C fails two, the pericardial effusion and its size, and reaches 0.78. E reaches 0.33, and D zero . The order is right, and the wrong side is visible. It still costs only a ninth.

> **Calculation.** Score with nine questions: B: 8 ÷ 9 = 0.89; C: 7 ÷ 9 = 0.78; E: nodule, lobe, size, 3 ÷ 9 = 0.33; D: 0 ÷ 9 = 0

Attributes were a weak point of one real system. The authors of a correction program for reports asked such questions about NV-Reason-CT, for at most 393 reports that their program later changed. Before the correction, the score was 0.686 for the presence of a finding [Liang et al. 2026e, Table 10], 0.433 for the place [Liang et al. 2026e, Table 10], and only 0.113 for the size [Liang et al. 2026e, Table 10]. These reports are a selection and may be harder than the average.

**To remember.** Report scores for attributes one by one, such as side, lobe, and size. In a mean over all questions, the error with the worst consequence disappears among harmless ones.

### Published values on CT-RATE

The table collects F1 values for generated reports on CT-RATE. Each number is defined by the columns to its right. “Taken over” means that the value stands in the cited paper but was not measured by its authors.

| System                                         |                                                                                               F1 | Average                                                                                       | Scans                                                                             | Additional inputs or conditions                                                                                 | Measured by                                                                    |
|:-----------------------------------------------|-------------------------------------------------------------------------------------------------:|:----------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------|
| NV-Reason-CT with corrections by learned rules |                                                              0.639 [Liang et al. 2026e, Table 1] | macro                                                                                         | 1,564 volumes                                                                     | evidence from separate classifiers and measurements                                                             | authors of the rules (Liang et al. 2026e)                                      |
| NV-Reason-CT                                   |                                                                0.565 [Liu et al. 2026b, Table 3] | macro                                                                                         | 3,002 volumes [Liu et al. 2026b, Section 4.1 Datasets]                            | none, labeller not named                                                                                        | authors of ORGANIC-3D (Liu et al. 2026b)                                       |
| NV-Reason-CT                                   | 0.592 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘5.1.2 CT-RATE report generation’] | macro                                                                                         | 3,002 volumes                                                                     | none                                                                                                            | its authors (Myronenko et al. 2026)                                            |
| NV-Reason-CT                                   | 0.601 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘5.1.2 CT-RATE report generation’] | macro                                                                                         | 3,002 volumes                                                                     | read from the model’s own list, without RadBERT                                                                 | its authors                                                                    |
| NV-Reason-CT                                   |                                                                0.623 [Yu et al. 2026, Table S17] | macro                                                                                         | 1,564 volumes                                                                     | none                                                                                                            | authors of ULTRA (Yu et al. 2026)                                              |
| NV-Reason-CT                                   |                                                                  0.627 [Yu et al. 2026, Table 8] | macro                                                                                         | 3,039 volumes                                                                     | none                                                                                                            | authors of ULTRA                                                               |
| NV-Reason-CT                                   |                                                              0.630 [Liang et al. 2026e, Table 1] | macro                                                                                         | 1,564 volumes                                                                     | none                                                                                                            | authors of the rules (Liang et al. 2026e)                                      |
| Decision-first model                           |                                                                0.6250 [Lee et al. 2026, Table 1] | macro                                                                                         | 3,039 volumes                                                                     | the model first writes yes or no for each finding, which is not scored                                          | its authors (Lee et al. 2026)                                                  |
| ARC-CT, retrieval of reports                   |                                                                 0.618 [Lee et al. 2026, Table 1] | macro                                                                                         | 3,002 volumes                                                                     | a classifier chooses an existing report                                                                         | taken over in (Lee et al. 2026)                                                |
| DCP-PD                                         |                                                               0.603 [Wang et al. 2026a, Table 4] | macro                                                                                         | 3,039 volumes [Lee et al. 2026, Table 1]                                          | predictions of a separate classifier                                                                            | its authors (Wang et al. 2026a)                                                |
| ULTRA                                          |                                                                  0.602 [Yu et al. 2026, Table 8] | macro                                                                                         | 3,039 volumes                                                                     | the model first lists the present findings, which is not scored [Yu et al. 2026, F.1 Setup, ‘Data and Targets’] | its authors                                                                    |
| ConDiff                                        |                                                                0.597 [Li et al. 2026b, Table 18] | weighted by frequency [Li et al. 2026b, Appendix E Additional Results, ‘Results per finding’] | 1,564 volumes of RadGenome-ChestCT, the version of CT-RATE with reports by region | a plan from classifiers                                                                                         | its authors (Li et al. 2026b)                                                  |
| DeCAD                                          |                                                               0.521 [Wang et al. 2026h, Table 4] | macro                                                                                         | number not stated in the table                                                    | none                                                                                                            | its authors (Wang et al. 2026h)                                                |
| Best variant of CheapCT                        |                                                               0.49 [Liang et al. 2026b, Table 9] | stated as CE-F1 only                                                                          | validation set                                                                    | none                                                                                                            | its authors (Liang et al. 2026b)                                               |
| Astra                                          |                                                                  0.487 [Yu et al. 2026, Table 8] | macro                                                                                         | 3,039 volumes                                                                     | trained on rewritten reports                                                                                    | authors of ULTRA                                                               |
| Astra                                          | 0.550 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘5.1.2 CT-RATE report generation’] | micro                                                                                         | 1,564 volumes                                                                     | references were rewritten                                                                                       | its authors (Wang et al. 2026b)                                                |
| CLarGen                                        |                                                       0.486 [Maye-Lasserre et al. 2026, Table 2] | macro                                                                                         | not stated                                                                        | a classifier chooses reports to imitate                                                                         | its authors (Maye-Lasserre et al. 2026)                                        |
| MonteRET                                       | 0.420 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘5.1.2 CT-RATE report generation’] | micro                                                                                         | 1,564 volumes                                                                     | retrieved reports                                                                                               | its authors (Lin et al. 2026b)                                                 |
| CT-CHAT                                        |                                                                  0.167 [Yu et al. 2026, Table 8] | macro                                                                                         | 3,039 volumes                                                                     | none                                                                                                            | authors of ULTRA                                                               |
| CT-CHAT                                        |                                                            0.184 [Hamamci et al. 2025b, Table 2] | macro                                                                                         | 3,039 volumes, from the published counts                                          | none                                                                                                            | authors of the CRG score (Hamamci et al. 2025b), partly the same as of CT-CHAT |

The labeller is RadBERT, with two exceptions in the rows on NV-Reason-CT. For 0.565 the labeller is not named, and 0.601 was read from the model’s own list. The table is a selection. Lecture 3.3 §10 lists four values for one further system, CT2Rep, from 0.14 to 0.53.

**One model, six values.** The rows of NV-Reason-CT without corrections concern the same released model and explain best why numbers from two papers do not belong beside each other.

- **0.592 and 0.601** come from the same reports. Only the reader changed. In the first case RadBERT read the text, in the second the model’s own closing list was used. The difference of 0.009 arises in the reading of finished reports.
- **0.623 and 0.627** come from one team and one protocol. Only the number of volumes differs, 1,564 with one for each examination and all 3,039.
- **0.592 and 0.627** differ in more than one respect. Two teams generated the reports, and the lists contain 3,002 and 3,039 volumes. Labeller, threshold, and average agree. We cannot say which difference counts. The 37 additional volumes are an unlikely reason, since they do not show the chest [Myronenko et al. 2026, Section 4.1 Datasets], and for the decision-first model they lowered the F1, from 0.628 to 0.625.
- **0.565 and 0.592** come from two teams with 3,002 volumes each. The list of scans is thus an unlikely reason for the difference. The team with the lower value does not name its labeller.
- **0.623 and 0.630** come from two further teams with 1,564 volumes each. Their programs and settings for writing the reports may differ. The team with 0.630 also let the model write all reports five times more, with other random draws of the words. The F1 lay between 0.621 [Liang et al. 2026e, Table 14] and 0.627 [Liang et al. 2026e, Table 14] each time, so chance in writing explains only a small part of the spread.

The six values span 0.065 . On the same 3,002 volumes, the decision-first model has 0.628 [Lee et al. 2026, Table 1] and NV-Reason-CT 0.592, a distance of 0.036, each measured by its own authors. Measured by other teams, NV-Reason-CT has between 0.565 and 0.630. Which of the two is better is therefore not settled by the published numbers. For all 3,039 volumes, the interval of the 0.6250 alone reaches from 0.611 to 0.638 [Lee et al. 2026, Appendix B Finding-Level Results].

> **Calculation.** Range of the six values of one model: 0.630 − 0.565 = 0.065; Decision-first model against the value of the authors of NV-Reason-CT, both on 3,002 volumes: 0.628 − 0.592 = 0.036

A value of a separate kind is the 0.614 of NV-Reason-CT in Lecture 1.3. There the model was asked about each finding and wrote no report.

**To remember.** Compare two systems only if one team ran both under one protocol. For all other pairs, a small difference says little. The values of one released model already span 0.065 between four teams, so a difference below that may come from the testing alone. This span rests on one system and one collection, and elsewhere it may be larger or smaller.

Further values, and results that need a note

- **ClinFusion** receives the indication and the body regions of the reference report [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘5.1.2 CT-RATE report generation’]. Its F1 of 0.216 and 0.239 counts single claims, matched by a language model. It has nothing in common with the F1 of 18 labels.
- **CT-AGRG** writes one sentence for each finding that a classifier has selected [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘5.1.2 CT-RATE report generation’]. Its F1 is that of the classifier in other clothes.
- **VoxelFM** uses another labeller, the language model GPT-OSS-120B [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘5.1.2 CT-RATE report generation’].
- **MonteRET** has a micro F1 of 0.420 and a macro F1 of about 0.365 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘5.1.2 CT-RATE report generation’], calculated afterwards by the authors of NV-Reason-CT.
- **FORA** was compared with NV-Reason-CT on CT-RATE by FORA’s authors, with their own labeller for 1,028 findings. NV-Reason-CT was trained on this collection [Er et al. 2026, Section 2.4 Concept-guided generation improves CT report completeness]. FORA learned from scans of the same hospital network, without the patients of the validation set [Er et al. 2026, Section 2.2 Recognition performance exceeds existing CT models in every examination type]. FORA had the higher recall, 27.7% against 23.3% [Er et al. 2026, Section 2.4 Concept-guided generation improves CT report completeness], and the score of a language model as judge was 0.675 against 0.679 [Er et al. 2026, Section 2.4 Concept-guided generation improves CT report completeness]. The “0.623” of this comparison is a balanced accuracy and no F1.
- **COLIPRI** compares its own encoders by the reports that a small language model writes from them. The macro F1 is 0.408 with alignment by report and by sentence and 0.441 when masked modelling is added [Wald et al. 2025b, Table 0.D.2]. In this step the starting weights and the training scans changed as well.
- **CT-CHAT** has a value of 0.174 [Wang et al. 2026d, Table 2] in a further paper, and four labellers gave between 0.172 and 0.222 (above). Even for a weak system the values differ by a third.
- **Micro and macro for the same reports.** In ULTRA’s table, NV-Reason-CT has a macro F1 of 0.627 and a micro F1 of 0.665 [Yu et al. 2026, Table S18]. For CT-CHAT they are 0.167 and 0.263 [Yu et al. 2026, Table S18]. The gap is largest for models that name frequent findings only.

**To remember.** Three questions sort such a list quickly: did the system receive anything besides the scan, did a classifier choose the findings, and who read the reports?

#### The CRG score as a formula (research level)

Let the recall be the share of the present findings that are named, and the false-positive rate the share of the absent findings that are named, both over all scans and findings together. Let $J$ be the recall minus the false-positive rate. The definition of the authors can then be written as (our derivation)

$$
\text{CRG} = \frac{1}{3 - 2J}.
$$

A report without any finding has a recall and a false-positive rate of 0, one with all findings has 1 for both, and in either case $J = 0$ and the score is 1/3. A perfect system has $J = 1$ and a score of 1. The overall share of present findings has dropped out. Frequent findings still count more than rare ones, because the recall is taken over all findings together. For CT-CHAT, the published counts are 2,224 findings named correctly, 8,311 missed, 3,081 invented, and 41,086 correctly not named [Hamamci et al. 2025b, Table 2]. The formula returns the published 0.368 .

> **Calculation.** CRG of CT-CHAT from the published counts: Recall: 2,224 ÷ (2,224 + 8,311) = 0.211; False-positive rate: 3,081 ÷ (3,081 + 41,086) = 0.070; J = 0.141, and 1 ÷ (3 − 0.283) = 0.368

**To remember.** A CRG of 0.37 looks like a third of the way and is much less. Calculate $J = (3 - 1/\text{CRG})/2$ before you judge a value. It is about 0.15 for a CRG of 0.37, and 0.50 for a CRG of 0.50.

## 4. Language models as judges

**In short.** A language model can read two reports and name matches and errors with their kind. This can reveal a wrong side. In the test of §2, GREEN also put paraphrases above reports with errors, although it did not count them as fully correct. The best-known judge, GREEN, was trained with pairs of reports on chest radiographs. On CT its verdicts are less reliable, and they favour normal statements. Several studies found that GREEN and the F1 of the findings rank the same systems differently.

### The judges in use

GREEN is a language model with 7 billion parameters. It was trained with 100,000 pairs of reports on chest radiographs [Ostmeier et al. 2024, Section 3.1 Generative Large Language Model, ‘3.1.1 Reference and Synthetic Candidate Rep…], whose errors had been listed by GPT-4. It distinguishes six kinds of error: false finding, missing finding, wrong place, wrong severity, and two errors in comparisons with an earlier examination. The formula of §1 turns its counts into a score. Its authors tested it on CT with 15 pairs of abdominal reports [Ostmeier et al. 2024, Section 5.2 OOD External Abdominal CT dataset]. The number of serious errors was then off by 5.3 on average, against 1.1 for reports on other kinds of images [Ostmeier et al. 2024, Section 5.3 Out-of-Chest X-ray Experiments], and further training with altered reports on several kinds of images lowered it to 3.1.

| Judge                     | What it checks                                                          | Made or trained with                                           | Compared with experts on CT                                                          |
|:--------------------------|:------------------------------------------------------------------------|:---------------------------------------------------------------|:-------------------------------------------------------------------------------------|
| GREEN                     | matches and six kinds of error                                          | pairs for chest radiographs                                    | by others (§5)                                                                       |
| CT-FineBench              | answers to questions on the attributes of each finding in the reference | reports on CT, general language model                          | by its authors, 200 reports (Yuan et al. 2026a)                                      |
| AtomiMed                  | single statements in both directions, findings first, then attributes   | four kinds of images, general language model                   | by its authors, 20 scans (Wang et al. 2026c)                                         |
| Claim score of ClinFusion | matched, missed, and invented findings                                  | general language model                                         | by its authors, 300 scans, 200 of them CT (Yuan et al. 2026b)                        |
| POLAR                     | eight kinds of error, normal and abnormal statements separately         | pairs for radiographs, CT, and MRI, judged by a language model | no [Buess et al. 2026 (POLAR), Limitations]                                          |
| Judge of ActiveCTR-Bench  | five aspects of an answer, among them invention                         | general language model                                         | by its authors, 90 answers [Qian et al. 2026 (ACTOR), D.5 LLM-Judge Human Agreement] |

POLAR addresses a gap that GREEN and the F1 leave open, the weight of an error. An error on an abnormal finding costs more than one on a normal statement, and an omission more than an invention [Buess et al. 2026 (POLAR), Section 4.3 Inference and Scoring]. The weights were set by hand and approved by one radiologist.

A judge may also be too strict. On a test with chest radiographs, language models found nearly all serious errors, and most of these models often punished harmless differences as well [Lu et al. 2026, Section 3.4 Results, ‘LLM-as-Evaluators detect errors but over-penalize harmless…’].

**To remember.** Ask of each judge on which kind of report it was trained and with whose verdicts. A judge taught by another language model repeats the opinion of that model, and only the comparison with radiologists shows whether this is good enough.

### Known weaknesses of GREEN on CT

GREEN appears in most recent papers on chest CT, so its behaviour deserves a list.

- **Normal statements count.** For one system, 88% of the matched items were statements of normality [Lee et al. 2026, Section 5 Finding Recovery and Reference-Template Agreement, ‘Template sensitivity in an…]. When the authors supplied the opening sentence of the reference’s layout and left all decisions unchanged, GREEN rose by 0.047, with an interval from 0.042 to 0.053 [Lee et al. 2026, Section 5 Finding Recovery and Reference-Template Agreement, ‘Template sensitivity in an…]. On AMOS-MM, mostly CT of abdomen and pelvis [Baharoon et al. 2025, ¶21], a rule added a normal sentence for each organ that a report did not mention. The test used the validation set with 400 cases [Baharoon et al. 2025, ¶21]. In the collection 30.3% of the cases have findings for the chest, which would be about 120 of the 400 [Calculation: Chest reports in the test, if the share of the collection holds there: 30.3% of 400 = 121]. For the chest scans the gain was small, from 0.260 [Baharoon et al. 2025, t4] to 0.287 [Baharoon et al. 2025, t4]. For the pelvis it was large, from 0.526 to 0.708, and the mean of chest, abdomen, and pelvis rose from 0.392 to 0.470. The starting reports already contained findings added by a second model. The report generator alone had 0.243 for the chest and 0.366 [Baharoon et al. 2025, t1] on average.
- **A finding is worth little.** A statistical analysis of 7,820 generated reports estimated what one statement adds, compared with silence (Li et al. 2026b). A correct “no X” added 0.025. A correct statement that X is present added only 0.005, with an interval from 0.001 to 0.008 [Li et al. 2026b, Table 14].
- **Denials may pass.** In the same analysis, the denial of a present finding went together with a value higher by 0.010, with an interval from 0.002 to 0.020 [Li et al. 2026b, Table 14]. Over 14 systems it was 0.006, and the interval contains zero [Li et al. 2026b, Table 14]. A gain by denials is thus uncertain, and a penalty was not found. In cleanly edited reference reports GREEN did subtract 0.035 more for a denial than for an omission [Li et al. 2026b, Appendix D Evaluation Details, ‘Controlled edits’] (see Lecture 3.3 §5).
- **Unfamiliar style disturbs it.** Reports by the general language model Gemma-3-27B contained introductory phrases, and the authors of CheapCT write that GREEN scored them unstably [Liang et al. 2026b, D.3 Downstream scores per backbone]. They generated the reports again with an instruction for the style. The agreement between GREEN and the quality of the encoders then rose from 0.20 to 0.50, still below the other three language models, with 0.77 to 0.97 (Liang et al. 2026b).

The authors of NV-Reason-CT draw the general conclusion that GREEN’s use on CT is outside its field and potentially less reliable [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘5.1.2 CT-RATE report generation’].

**To remember.** If you report GREEN, add the number of normal statements per report beside it. A system that gains in both and not in the F1 of the findings has probably learned to write more normal sentences.

### Two metrics, two winners

What do these weaknesses do to a ranking? Four studies scored several systems with both metrics under one protocol.

| Study                                       | Comparison                                     |              F1, macro unless noted | GREEN |
|:--------------------------------------------|:-----------------------------------------------|------------------------------------:|------:|
| DeCAD’s authors                             | CT-CHAT                                        |  0.178 [Wang et al. 2026h, Table 4] | 0.422 |
|                                             | AdaRAG-CT, a published model with retrieval    |  0.418 [Wang et al. 2026h, Table 4] | 0.263 |
|                                             | DeCAD                                          |                               0.521 | 0.420 |
| ORGANIC-3D’s authors (Liu et al. 2026b)     | CT-CHAT                                        |   0.173 [Liu et al. 2026b, Table 3] | 0.469 |
|                                             | NV-Reason-CT                                   |   0.565 [Liu et al. 2026b, Table 3] | 0.406 |
| ConDiff’s authors, F1 weighted by frequency | word-by-word model without a plan              |   0.457 [Li et al. 2026b, Table 18] | 0.500 |
|                                             | the same kind of model with a plan of findings |   0.572 [Li et al. 2026b, Table 18] | 0.483 |
| Correction with learned rules               | drafts                                         | 0.462 [Liang et al. 2026e, Table 1] | 0.505 |
|                                             | corrected reports                              | 0.577 [Liang et al. 2026e, Table 1] | 0.498 |

The column F1 compares the lists of findings, and the column GREEN contains the judge’s score. In the first study, CT-CHAT has the highest GREEN of twelve systems and one of the lower F1 values. In the second it shares the highest GREEN of eight systems, and its F1 is the third lowest. In the other two, a change that recovered many findings raised the F1 by more than 0.11 and lowered GREEN slightly. CT-FineBench sided with the F1 in the last study and rose from 0.262 to 0.414 (Liang et al. 2026e).

None of these studies asked radiologists who is right. The known preference for normal statements makes GREEN the less credible one here, but the F1 has its own blind spots (§3).

**To remember.** Report one score for findings and one for whole reports. If they disagree, read about twenty reports to find the reason, and do not choose the metric that favours your system.

## 5. Agreement with radiologists

**In short.** A metric is trusted if it orders reports as radiologists do. Two orders have to be distinguished: reports for different patients, and several reports for the same scan. The choice between two systems concerns the second, which is measured less often. On CT, the agreement found so far is weak for most metrics. In all three studies that compared several metrics on whole reports, the metric made by the authors came out best.

### Rank correlation

The usual measure is Kendall’s rank correlation $\tau_K$. It takes every pair of reports and asks whether metric and radiologist put the two in the same order. The number of pairs in the opposite order is subtracted from the number in the same order, and the difference is divided by the number of all pairs. The result is 1 for the same ranking, −1 for the reverse, and about 0 if the two have nothing to do with each other. If pairs are tied, it is divided by a slightly smaller number, the square root of the product of the numbers of pairs without a tie in each ranking.

**The five candidates.** They form ten pairs. We take our count of serious errors in place of a radiologist. Nine pairs can be used, because B and C have equally many errors. ROUGE-L orders four of the nine correctly and five the wrong way round, and $\tau_K$ is −0.11. All four pairs with A are among the wrong ones. BLEU-4 reaches 0.11, the F1 of the findings 0.89, and GREEN’s formula 1.00 . The last value is no surprise, because the formula contains our own count. We chose the candidates to show weaknesses, so these values say nothing about real reports.

> **Calculation.** Rank correlation with our count of errors: Ten pairs, one with equal errors; ROUGE-L: (4 − 5) ÷ √(10 × 9) = −0.11; BLEU-4: (5 − 4) ÷ √(10 × 9) = 0.11; F1: A and B are equal, (8 − 0) ÷ √(9 × 9) = 0.89; GREEN’s formula: (9 − 0) ÷ √(9 × 9) = 1.00

Three more things decide the meaning of a published value: who judged and how many, how well these judges agree with each other, and which reports were compared.

**To remember.** A rank correlation without the agreement between the radiologists has no scale. If two readers agree with 0.6, even a perfect metric stays well below 1. By our calculation it reaches about 0.71 with each of them, if their errors are independent and equally large, and if the true quality and the errors are normally distributed .

> **Calculation.** A perfect metric beside two readers with a rank correlation of 0.60: Correlation of the values: sin(π × 0.60 ÷ 2) = 0.809; With each reader: √0.809 = 0.899; As a rank correlation: 2 ÷ π × arcsin(0.899) = 0.71

### Between patients and within one scan

Scans differ in difficulty. A scan with ten findings leads to many errors in every report, and a normal scan to few. A metric that merely gives low values to difficult scans will agree with the number of errors, if all reports are compared with each other. It may still be unable to say which of two reports for the same scan is better. The correlation over all pairs is called *pooled*, and the one over pairs for the same scan *within-study*.

**Figure 2.** A metric can agree over all reports and fail within each scan. Each point is one of 150 simulated reports, three for each of 50 scans. Lines join the three reports for the same scan. At the start, the metric follows only the difficulty of the scan: the value over all pairs is 0.56, and the one within the scans is 0.00. *Try:* let the metric follow the quality of the report in place of the scan. The first value falls to 0.35, and the second rises to 0.71. *Simplified:* one random draw from a model of ours, chosen because its values lie close to the middle of 200 draws. Nine in ten of these gave between 0.47 and 0.64 over all pairs at the start, and between 0.27 and 0.45 for the setting “the report”.

The proportions explain it. Three reports for each of 50 scans form 11,175 pairs, and 150 of these concern the same scan, 1.3% . A pooled value consists almost entirely of comparisons between patients.

> **Calculation.** Pairs within and between scans: 150 reports: 150 × 149 ÷ 2 = 11,175 pairs; Within scans: 50 × 3 = 150; 150 ÷ 11,175 = 1.3%

A value within the scans has a limit as well, because it concerns single pairs of reports. If two systems are compared by their means over many scans, random errors of a metric cancel, whereas a constant preference, for example for normal sentences, remains. A low value therefore does not prove that a metric puts two systems in the wrong order, and a high one does not exclude it.

On chest radiographs, the pooled value and the one within the scans were measured for the same reports, with 208 examinations and three candidates each (Xu et al. 2025a). BLEU had no clear relation to the number of serious errors over all pairs [Xu et al. 2025a, Table 2] and a weak one in the right direction within the examinations, 0.15 [Xu et al. 2025a, Table 2]. GREEN had 0.18 [Xu et al. 2025a, Table 2] and 0.20 [Xu et al. 2025a, Table 2]. The values within the examinations rest on 89 of the 208 examinations for BLEU and 159 for GREEN. (The paper gives these values with a minus sign, because it correlates with errors.) The two kinds of comparison can thus lead to different conclusions, in either direction. All values are low, although GREEN reaches 0.63 [Ostmeier et al. 2024, Table 6] on ReXVal, the collection on which most metrics are tested.

**To remember.** To choose between systems, look for agreement within one scan, between reports of real systems. A high value over reports of many patients answers another question.

ReXVal, the usual test on chest radiographs

For ReXVal, six radiologists [Yu et al. 2023 (RadCliQ, Patterns), Alignment between automated metrics and radiologists] counted errors in 200 reports for 50 examinations [Yu et al. 2023 (RadCliQ, Patterns), Composite metric RadCliQ]. No system wrote these reports. For each metric, the existing report with the highest score was chosen from a large collection. The values below are rank correlations with the number of all errors.

| Metric              |                                                                                    First authors |                     Authors of GREEN |                Authors of AtomiMed |
|:--------------------|-------------------------------------------------------------------------------------------------:|-------------------------------------:|-----------------------------------:|
| BERTScore           | 0.511 [Yu et al. 2023 (RadCliQ, Patterns), Alignment between automated metrics and radiologists] | 0.49 [Ostmeier et al. 2024, Table 6] | 0.521 [Wang et al. 2026c, Table 2] |
| RadGraph F1         | 0.515 [Yu et al. 2023 (RadCliQ, Patterns), Alignment between automated metrics and radiologists] | 0.57 [Ostmeier et al. 2024, Table 6] | 0.585 [Wang et al. 2026c, Table 2] |
| ROUGE-L             |                                                                                                – | 0.56 [Ostmeier et al. 2024, Table 6] | 0.570 [Wang et al. 2026c, Table 2] |
| GREEN               |                                                                                                – |                                 0.63 | 0.626 [Wang et al. 2026c, Table 2] |
| Between the experts |                                                                                                – | 0.81 [Ostmeier et al. 2024, Table 6] |                                  – |

AtomiMed’s authors do not say whether they counted all errors or serious ones. The same metric moves by up to 0.07 between papers, because versions and programs differ. ROUGE-L does well here and badly in the tests of §1 and §2. The candidates of ReXVal are written by radiologists in the same style as the reference, so that common words are a better sign of common content.

**To remember.** A good value on ReXVal is no evidence for CT. It concerns short reports on radiographs, chosen by the metrics themselves.

### Evidence on CT

We found five studies that compare metrics with experts on CT reports or parts of them. The first three also introduce a metric of their own, and by the rank correlation it comes out best each time.

| Study                                      | Reports                                                                                                                                                                                                                            | Experts                                                                                                        | Comparison                        | Result                                                                                                                                 |
|:-------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------|:----------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------|
| CT-FineBench (Yuan et al. 2026a)           | 100 by CT-CHAT on CT-RATE, 100 by the Merlin model on abdominal CT                                                                                                                                                                 | two, average of a scale of ten points [Yuan et al. 2026a, Section 5.3 Correlation Result]                      | between patients, one system each | see below                                                                                                                              |
| AtomiMed (Wang et al. 2026c)               | 10 systems on 20 scans of AMOS [Wang et al. 2026c, Section 3.1 Experiment Settings, ‘Evaluation Benchmarks and Paradigms’], abdominal CT                                                                                           | one radiologist [Wang et al. 2026c, Section 3.1 Experiment Settings, ‘Implementation and Evaluation Protocol’] | within one scan                   | see below                                                                                                                              |
| ClinFusion (Yuan et al. 2026b)             | 4 systems on 100 chest CT, 100 abdominal CT, and 100 radiographs [Yuan et al. 2026b, Section 2.3 Clinical Validation with Expert Radiologists]                                                                                     | six radiologists, with the images                                                                              | within one scan                   | own metric best among eleven, 0.511 [Yuan et al. 2026b, Section 2.3 Clinical Validation with Expert Radiologists], all images together |
| ActiveCTR-Bench (Qian et al. 2026 (ACTOR)) | 90 answers on chest CT                                                                                                                                                                                                             | three radiologists                                                                                             | one judge only                    | linear correlation of 0.764 to 0.942 [Qian et al. 2026 (ACTOR), D.5 LLM-Judge Human Agreement] for five aspects, lowest for inventions |
| PETAR (Maqbool et al. 2025)                | 116 pairs of descriptions of lesions on PET/CT [Maqbool et al. 2025, Section 5.3 Human evaluation], no whole reports, errors in measured values, such as the size, not counted [Maqbool et al. 2025, Section 5.3 Human evaluation] | five physicians of nuclear medicine                                                                            | descriptions of different lesions | GREEN best with 0.592, BLEU 0.214 [Maqbool et al. 2025, Table 4] (Spearman)                                                            |

**CT-FineBench** gives the values for whole reports on chest CT, and they depend on the data.

| Metric       |                  $\tau_K$ on CT-RATE | $\tau_K$ on the Merlin data set |
|:-------------|-----------------------------------:|------------------------------:|
| CT-FineBench | 0.378 [Yuan et al. 2026a, Table 4] |                         0.306 |
| BLEU-2       | 0.353 [Yuan et al. 2026a, Table 4] |                         0.089 |
| RaTEScore    | 0.320 [Yuan et al. 2026a, Table 4] |                         0.227 |
| BERTScore    | 0.262 [Yuan et al. 2026a, Table 4] |                         0.217 |
| RadGraph F1  | 0.137 [Yuan et al. 2026a, Table 4] |                         0.251 |
| ROUGE-L      | 0.115 [Yuan et al. 2026a, Table 4] |                         0.070 |
| GREEN        | 0.063 [Yuan et al. 2026a, Table 4] |                         0.179 |

On chest CT, BLEU-2 is second and GREEN last. On abdominal CT, BLEU-2 falls to the sixth place, and RadGraph F1 rises to the second. By the linear correlation on the abdominal reports, RadGraph F1 (0.369) and RaTEScore (0.334) are even ahead of the authors’ own metric (0.326). With 100 reports, a metric without any relation to the experts still shows values of about ±0.07 by chance . This formula assumes that no two reports have the same value. GREEN’s 0.063 on chest CT cannot be told from zero. The paper reports neither intervals nor the agreement of its two experts.

> **Calculation.** Chance variation of the rank correlation with 100 reports: Variance: 2 × (2 × 100 + 5) ÷ (9 × 100 × 99) = 0.0046; Square root: 0.068

**AtomiMed** asks the question that matters for a choice between systems. Its answer depends on how agreement is measured. By the rank correlation on the 20 CT scans, METEOR (0.436 [Wang et al. 2026c, Table 3]), ROUGE-L (0.421 [Wang et al. 2026c, Table 3]), and RaTEScore (0.400 [Wang et al. 2026c, Table 3]) are ahead of GREEN (0.328 [Wang et al. 2026c, Table 3]). By the share of comparisons in which metric and radiologist agree, GREEN has 47% and the other three 27 to 29%. AtomiMed itself leads by both, with 0.740 and 84% [Wang et al. 2026c, Table 3]. On radiographs GREEN had 0.648 [Wang et al. 2026c, Table 3], about twice its value on CT. Its agreement with this one radiologist is thus lower outside the kind of report it was trained on. (The collection that the paper calls RadGenome contains brain MRI and must not be confused with RadGenome-ChestCT.)

**ClinFusion** provides what the others lack: several radiologists, chest CT among the cases, and a value for their agreement. On a scale from 0 to 1, the concordance of the six was 0.678 on CT [Yuan et al. 2026b, Section 2.3 Clinical Validation with Expert Radiologists]. The values of the other metrics are given only in a figure, and chest CT is not reported separately, neither for the metrics nor for the 0.678, which includes the abdominal scans. Two of the four systems are versions of ClinFusion.

Taken together, no metric is established as a substitute for radiologists on chest CT. The two studies that compare reports for one scan rest on one radiologist with abdominal scans, and on six radiologists with three kinds of images in one number.

**To remember.** Use metrics to discard clearly worse systems during development. For the choice between two good ones, let two radiologists read the reports of both on the same scans, without knowing which is which.

Studies in which physicians judged or used generated CT reports

| Study                                | What was read                                                                                                                                                                         | By whom                                                                          | Result, as reported by the makers                                                                                                                                                   |
|:-------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| CT-CHAT (Hamamci et al. 2024b)       | 150 scans of CT-RATE, chosen by an automatic score in three groups [Hamamci et al. 2024b, Benchmarking the CT-CHAT model], reports of three systems                                   | three radiologists                                                               | 3.4 to 4.5 of 10 points [Hamamci et al. 2024b, Benchmarking the CT-CHAT model], the others below                                                                                    |
| ClinFusion (Yuan et al. 2026b)       | 300 cases, 200 of them CT, reports of four systems                                                                                                                                    | six radiologists                                                                 | own system with tools ranked first                                                                                                                                                  |
| MonteRET (Lin et al. 2026b)          | 50 chest CT scans, reports of the system and of its simpler version [Lin et al. 2026b, Section 4.6 Human evaluation]                                                                  | four residents                                                                   | milder errors for all four readers [Lin et al. 2026b, Section 2.6 Evaluation by human experts and LLM-as-a-Judge]                                                                   |
| MedRegion-CT (Kyung et al. 2025b)    | 50 scans from an external hospital [Kyung et al. 2025b, Section 6 Radiologist Reader Study], reports of several systems                                                               | one senior resident                                                              | 7.0 of 10 points, the second system 4.4                                                                                                                                             |
| Astra (Wang et al. 2026b)            | 40 chest and 40 abdominal scans [Wang et al. 2026b, Section 4.6 Human–AI collaboration study], reports drafted with and without the system                                            | for each body region four radiologists drafted and one senior radiologist scored | drafting time on chest CT shorter by 28.5 and 30.7% [Wang et al. 2026b, Section 2.5 Astra improves clinical efficiency and diagnostic quality in human–AI collabo…], quality higher |
| CARE, drafting (Zhuang et al. 2026)  | 20 scans, reports drafted with and without the system [Zhuang et al. 2026, Section 2.3 Vision–language tasks, ‘Report generation’] (chest and abdomen [Zhuang et al. 2026, Table 31]) | four radiologists drafted, three others compared                                 | drafts with the system preferred in 67.5% [Zhuang et al. 2026, Section 2.3 Vision–language tasks, ‘Report generation’]                                                              |
| NV-Reason-CT (Myronenko et al. 2026) | 10 scans [Myronenko et al. 2026, Section 5.5 Subjective Evaluation with Expert Radiologists], half chest and half abdomen, always first without and then with the system              | two radiologists                                                                 | reported time 26 and 13 minutes [Myronenko et al. 2026, Section 5.5 Subjective Evaluation with Expert Radiologists, ‘Time & Efficiency’]                                            |
| PETAR (Maqbool et al. 2025)          | 116 pairs of descriptions of single lesions on PET/CT, errors in measured values, such as the size, not counted                                                                       | five physicians of nuclear medicine                                              | generated text preferred in 15, equal in 54, worse in 47 [Maqbool et al. 2025, Table 5]                                                                                             |

CARE’s larger trial concerns diagnoses and not reports. It is described in Lecture 5.2.

**To remember.** Half of these studies compare a system with other systems. Only a comparison with the unaided work of radiologists says whether it helps, and there the order of the readings has to be exchanged between the readers.

## 6. Scores without the scan

**In short.** In one study, systems that received the scan of another patient still earned on average two thirds of the F1 of their findings and nine tenths of their GREEN. A language model without any scan answered 61% of the questions in one test on chest CT. A score can be judged only beside the score that is reached without the right scan. This *floor* has to be measured for each system and each metric.

### Nine variants with exchanged scans

The authors of CheapCT trained language models with the features of six encoders, one of them a combination of two others (Liang et al. 2026b). The experiment described here uses one of the four language models, Llama 3.1 with 8 billion parameters. The paper does not say which average its F1 uses. Three of the encoders were used in two variants, with averages over a grid and with a method that merges similar neighbours (ORCA, see Lecture 2.1 §4), which gives nine systems. Each of them was then scored three times. The first time it received the features of the right scan, the second time those of a randomly chosen other scan [Liang et al. 2026b, Section 5.5 The floor control], and the third time noise. Lecture 1.3 §7 discussed the F1 of this experiment. Here the two metrics are compared.

On average over the nine variants, the F1 falls from 0.42 to 0.28 with an exchanged scan and to 0.20 with noise [Liang et al. 2026b, Section 5.5 The floor control]. GREEN falls from 0.31 to 0.29 and 0.12 [Liang et al. 2026b, Table 2]. The wrong patient thus keeps 67% of the F1 and 93% of GREEN .

> **Calculation.** Share of the score that remains with an exchanged scan: F1: 0.277 ÷ 0.416 = 67%; GREEN: 0.289 ÷ 0.310 = 93%

**Figure 3.** The F1 separates the right scan from a wrong one, and GREEN hardly does. Each row is one variant of an encoder. The filled point is the score with the right scan, the open one the score with the scan of another patient, and the line between them is the difference. *Try:* change the metric, and compare the length of the lines. *Simplified:* one training for each variant on CT-RATE, and values rounded to two decimals by the authors.

The mean hides a large spread. For the five best variants the F1 gains 0.16 to 0.22 from the right scan. For the weakest, BTB3D with averages over a grid, the scores with the right and the wrong scan are both 0.31 [Liang et al. 2026b, Table 9]. By this score, its reports fit the right patient no better than another one, and an F1 of 0.31 alone would not have shown it. Two equal averages do not prove that the model ignores the scan. Gains for some patients and losses for others can cancel, and the F1 does not see details such as the side. Whether the model uses the scan would have to be tested patient by patient and finding by finding. For GREEN the gain is between 0 and 0.04 for all nine .

> **Calculation.** Gain by the right scan, variant by variant: F1: 0, 0.07, 0.22, 0.22, 0.08, 0.09, 0.16, 0.20, 0.21; GREEN: 0, 0.01, 0.03, 0.04, 0.02, 0.02, 0.02, 0.03, 0.02

With noise, GREEN behaves differently. It hardly changes for one variant, from 0.33 to 0.31, and falls to zero for another [Liang et al. 2026b, Table 9]. The authors explain that noise can still lead to fluent standard sentences, which GREEN partly rewards [Liang et al. 2026b, D.2 Floor control per encoder]. Our reading of both results is that GREEN recognises whether a text is a usual report, and hardly whether it is the report of this patient. The authors write that GREEN moves the same way [Liang et al. 2026b, Section 5.5 The floor control] as the F1, and it put the nine variants in nearly the same order as their probe, with a rank correlation (Spearman) of 0.97 [Liang et al. 2026b, Section 5.1 Forecast agreement]. In this experiment GREEN thus ordered the encoders, although its values changed little with the scan of another patient. Both can be true, because the order compares the averages of different encoders, which run from 0.25 to 0.35, and the exchange compares each encoder with itself, where the difference is at most 0.04. The averages with the wrong scan even follow nearly the same order, with a rank correlation (Spearman) of about 0.9 . The order alone therefore does not show that the reports fit their patients.

> **Calculation.** GREEN of the nine variants, right and exchanged scan: Right scan: 0.25 to 0.35; Exchanged scan: 0.25 to 0.31; Spearman’s rank correlation of the two columns, from rounded values: 0.92

The scores for wording are no better: BLEU-4 is about 0.20 [Liang et al. 2026b, Table 2] with the right scan and 0.18 with a wrong one.

Released models have such floors as well. The authors of ORGANIC-3D built reports from the answers of each model and also compared them with the reference of another patient (Liu et al. 2026b). CT-CHAT kept an F1 of 0.275 of its 0.405, and NV-Reason-CT 0.227 of its 0.600 (see Lecture 2.3 §4).

**To remember.** Noise is a poor substitute for an exchanged scan, because it can also destroy the language. Use the scan of another patient, and report the difference for each metric.

### Floors that need no experiment

Some floors follow from the definition of the metric.

| Constant answer                        | Metric                   | Its value |
|:---------------------------------------|:-------------------------|:----------|
| No finding, in every report            | F1 of the findings       | 0         |
| No finding, or every finding           | CRG                      | 1/3 (§3)  |
| Every finding, with a frequency of 20% | F1 of this finding       | 0.33      |
| Any constant or random answer          | AUROC                    | 0.5       |
| The normal report D of §1              | GREEN’s formula, by hand | 0.33      |

Another judge, CRIMSON, has such a floor built into its scale. It runs from −1 to 1, and 0 is the value of a normal report [Khlaut et al. 2026a, Table 4]. In a study on abdominal CT, by the authors of one of the systems, all four stood below 0, among them two with a GREEN of 0.316 [Khlaut et al. 2026a, Table 4] and 0.324 [Khlaut et al. 2026a, Table 4]. By the definition of the scale, a constant normal report would thus have been better than each of them, which the GREEN values do not show. This was not measured.

The last row of the table is our example and depends on the number of normal statements in the reference. We searched the held papers for a measured GREEN of a constant normal report on CT and found none. It would be a useful line in every table.

The third row matters for questions with yes or no. A model that always answers yes finds everything, and a fifth of its answers are right . For the 18 findings of CT-RATE, the authors of DeCAD measured the constant yes and obtained a macro F1 of 0.310 [Wang et al. 2026h, E.3 Additional Analysis of Diagnostic VQA, ‘E.3.2 How the disease-specific yes/no formula…]. They also asked five models about each of the 18 findings, once with the right scan and once with that of another patient (Wang et al. 2026h). For CT-CHAT the F1 fell only from 0.314 to 0.267 [Wang et al. 2026h, Table 12], because it answered yes to most questions in both cases and still named 80% of the findings with the wrong scan. Its 0.314 is hardly more than the constant yes earns without any scan. The AUROC fell from 0.697 to 0.514, almost to chance. For the best of the five, a published model named RadSight, the F1 fell from 0.497 to 0.207 and the AUROC from 0.823 to 0.518 [Wang et al. 2026h, Table 12]. All five ended between 0.514 and 0.532. The AUROC has the same floor for every system, and the F1 does not.

> **Calculation.** F1 of a constant yes at a frequency of 20%: Precision 0.20, recall 1; 2 × 0.20 × 1 ÷ (0.20 + 1) = 0.33

**To remember.** Print the floor in the same table as the score. A reader who sees 0.31 beside a floor of 0.31 knows that this score gives no evidence that the scan was read.

### What exactly is exchanged

An exchange tests only the path that it interrupts. In ConDiff, classifiers first read the scan and write a plan of the findings. A language model then writes the report from this plan and from the visual tokens. The authors exchanged the visual tokens and kept the plan. On 200 scans the F1, weighted by frequency, was 0.607 with the right tokens and 0.605 with those of another patient, and GREEN 0.498 in both cases [Li et al. 2026b, Table 20]. This does not mean that the system ignores the scan. The scan enters through the classifiers, as the authors write [Li et al. 2026b, Appendix E Additional Results, ‘Dependence on the visual prefix’]. It does mean that, on average over these scans, the exchange of the visual tokens made no difference that these metrics can see.

**To remember.** In a system with several parts, exchange the scan once for the whole system and once for each path. The first run gives the floor, and the others show what is lost if one path carries the wrong scan. If two paths carry the same information, the exchange of one alone changes little, although both depend on the scan.

### A language model without any scan

CT-SpatialVQA is a collection of 9,077 questions on place and side, derived from reports of CT-RATE. A preprint by a single author asked how much of it can be answered from the text of the questions (Kilicarslan 2026). A general language model, Claude Opus 5.5 by Anthropic, answered 2,270 of the questions once without any scan and once with a program in which it could open the slices. Three language models judged all answers without knowing which system had written them.

| System                                                         |                    Judged correct | 95% interval |
|:---------------------------------------------------------------|----------------------------------:|:-------------|
| General model with the viewer                                  | 68.4% [Kilicarslan 2026, Table 1] | 65.7 to 71.0 |
| General model without a scan, all questions on a scan together |                             60.9% | 57.9 to 64.0 |
| General model without a scan, each question alone              |                             59.0% | 56.3 to 61.8 |
| CT-CHAT with the scan, published answers                       |                             49.7% | 46.9 to 52.6 |

A model without eyes is thus ahead of the best published model for CT volumes in this test. Three sources of the right answers are described. Questions with yes or no were answered correctly in 92.6% without the scan and 91.6% with it [Kilicarslan 2026, Section 3.1 Text alone scores 61%; access to the CT viewer adds 7 points], so they measure next to nothing about the image. In 45% of the correct open answers [Kilicarslan 2026, Section 3.2 Where the text-only answers come from], at least half of the important words stood in the question already. Others were the most usual places, such as the lower end of the oesophagus for a hiatal hernia (stomach pushed into the chest). Ten volumes even show the head or neck in place of the chest, and 71% of their questions were answered correctly without the scan.

The viewer added 7.4 percentage points, with an interval from 5.6 to 9.3 [Kilicarslan 2026, Table 2]. This difference is what the test says about reading the scan. A part of it may come from the viewer, which marks left and right and can check a side [Kilicarslan 2026, Section 4 Discussion, ‘Limitations’]. For CT-CHAT the author repeated both runs. The scan added 2.7 points, from 52.6 to 55.3% [Kilicarslan 2026, Section 3.4 CT-CHAT with and without the image]. The rest of the distance between the two models comes from language and general knowledge.

The study has limits that its author names. It covers a quarter of the questions with one general model, each condition was run once, and no radiologist checked the answers. Two of the three judges belong to the family of the tested model. The third, from another family, judged CT-CHAT more strictly and saw a similar gain through the viewer [Kilicarslan 2026, Table 1]. Lecture 2.2 §5 treats the answers on the side.

Such shortcuts can be avoided when a test is built. The authors of OmniCT let a language model rewrite their questions and make the wrong options more plausible. With the scan of another patient, the share of right answers on CT volumes, averaged over 13 groups of organs of chest, abdomen, and spine, fell from about 77% to 28%, where guessing gives 25% (values for each organ [Lin et al. 2026a, Table 14], for the lungs 67.2 and 29.4%).

> **Calculation.** Mean over the 13 organs in OmniCT’s test: Right scan: 77.4%; Exchanged scan: 27.8%; Noise: 25.0%

**To remember.** Before you use a collection of questions, let a language model answer it without images. Report separately the kinds of questions that it answers far better than by guessing, for example those with yes or no, and give the paired difference between the runs with and without images for the other kinds. Do not remove single questions because they were answered correctly, since some of them were guessed. Equal results of both runs are no reason to remove a question, because the model may simply not have read the image.

## 7. What to report

**In short.** No single metric is sufficient, and a small group can still give a sound evaluation. It needs the F1 of the findings with a complete description, one judge for whole reports, separate counts of wrong sides and denials, a run with exchanged scans, and two radiologists who read about fifty scans. This list is our proposal, drawn from the sections above.

### A list for one GPU

The list assumes the constructed hospital with one GPU of 48 GB (see Lecture 2.4 §6), a finished report generator, and an older system to compare it with. The judge GREEN needs about 14 GB for its weights and fits on this GPU after the report generator has finished. RadBERT is much smaller.

> **Calculation.** Memory of a judge with 7 billion parameters: 7 billion × 2 bytes = 14 GB, without working memory

| Step              | What to report                                                                                                                                                 | What it guards against                            |
|:------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------|
| 1\. Description   | labeller and its version, average, threshold, list and number of volumes, parts of the report that are scored, everything the system receives besides the scan | values that cannot be compared (§3)               |
| 2\. Findings      | macro and micro F1, precision and recall for each finding, with 95% intervals over patients                                                                    | a mean that hides rare findings                   |
| 3\. Attributes    | wrong sides, wrong lobes, wrong sizes, and denied findings, each as a count per 100 reports                                                                    | errors that no label contains (§3)                |
| 4\. Whole reports | one judge, with its exact version, and the number of normal statements and of words per report                                                                 | gains by normal sentences (§4)                    |
| 5\. Floor         | steps 2 and 4 with the scans of other patients, and a constant normal report                                                                                   | scores that do not depend on the scan (§6)        |
| 6\. Known errors  | the values of all metrics for candidates like those of §1 and one with an invented finding, made from your own references                                      | a metric that does not notice what you care about |
| 7\. Groups        | step 2 separately by sex, age, and scanner, as far as the numbers permit                                                                                       | a system that fails for some patients             |
| 8\. Readers       | two radiologists compare the reports of both systems for the same 50 scans, without knowing the system, and also open the scan                                 | all errors shared by metric and reference         |

For step 7, FORA gives an example. Its AUROC over all findings differed by 0.002 between the sexes and 0.02 between makers of scanners, and by age it ran from 0.873 to 0.925 [Er et al. 2026, Section 2.2 Recognition performance exceeds existing CT models in every examination type]. These values concern the recognition of findings and not the reports.

If time is short, steps 1, 2, and 5 come first. They need no new program, only a second run of the generator with the scans in another order.

**To remember.** Write the list and choose the main metric before you see any result. A metric that is chosen afterwards is nearly always the one that looks best.

### What fifty scans can show

Fifty scans are our choice, and MonteRET and MedRegion-CT used the same number. Suppose that a radiologist prefers the new system for half of the scans. The 95% interval of this share is about 36 to 64% . Only a clear preference, observed for about two thirds of the scans or more, can be told from chance in this way. Even a system that is truly preferred for two thirds of all scans reaches a clear result in only about 60% of such studies, and about 77 scans are needed for 80% . A smaller difference needs more scans.

> **Calculation.** Interval of a preference for 25 of 50 scans: Standard error: √(0.5 × 0.5 ÷ 50) = 0.071; 0.5 ± 1.96 × 0.071 = 0.36 to 0.64

> **Calculation.** Chance of a clear result with a true preference of two thirds: 50 scans: at least 33 preferred, 60%; From 77 scans on: always at least 80%

The two radiologists should score the same scans independently. Their agreement with each other is a result of its own. If they often disagree on which report is better, the systems may be equally good for practical purposes, or the question was unclear, or the two weigh errors differently.

**The five candidates under this list.** Step 2 rejects D and E, with an F1 of 0 and 0.40. Step 3 finds the wrong side of B and the denial of C, which the F1 rates with 1.00 and 0.86. Step 5 would show for a real system whether it writes report D for every patient. Only A remains, the report that BLEU-4 and ROUGE-L had put last.

This list covers the evaluation during development. It does not show that patients or radiologists benefit. Trials for this purpose, and the tests before a release, are the subject of Lecture 5.2.

**To remember.** Let the readers say why they prefer a report, in one of the error categories of step 3. The reasons tell you which automatic count was missing.

## 8. Summary

A metric compares a generated report with the report of one radiologist and answers one narrow question. The five candidates for the constructed scan show how narrow. BLEU-4 and ROUGE-L gave 0.93 and 0.97 to a report with the effusion on the wrong side, and 0.05 and 0.31 to a correct report in other words. The F1 of the findings gave 1.00 to both. Of the four metrics, only a count of matches and errors by hand found the wrong side.

On real CT reports the same pattern was measured. Four of seven metrics preferred reports with inserted errors to faithful paraphrases. GREEN, a judge trained with reports on radiographs, recognised the errors. It also gave low values to paraphrases, rewarded normal sentences, and in four studies ranked systems differently from the F1.

Published F1 values on CT-RATE differ in the average, the scans, the inputs, and the team. One released model, NV-Reason-CT, has six values from 0.565 to 0.630. A smaller difference between two papers may therefore come from the testing alone. This span comes from one system on one collection.

The agreement with radiologists on CT is weak for most metrics, and the order of the metrics changes between data sets and between measures of agreement. High values usually come from comparisons between patients, while the choice of a system needs comparisons within one scan. The studies are small, and in all three that compared several metrics on whole reports, the metric of the authors was best by rank correlation.

A score also needs its floor. In one study with nine variants of encoders, the scan of another patient lowered the F1 from 0.42 to 0.28 and GREEN from 0.31 to 0.29 on average. GREEN still put the encoders in nearly the same order as a separate test of their features. A general language model without any scan answered 61% of the questions in a test on chest CT. A small group can therefore gain most by describing its F1 completely, repeating the evaluation with exchanged scans, and asking two radiologists.

**To remember.** When you read a new paper on report generation, look for three things first: the kind of F1, the floor, and the readers. If all three are missing, its table shows progress only against itself.

## 9. Open questions

We searched the publications collected for this series for words such as reader study, blinded, Kendall, exchanged scan, blind, and the names of the metrics. The following questions remained open there. Other publications may have answered them.

- **Which metric picks the better of two reports for the same chest CT?** ClinFusion’s study contains 100 chest scans and six radiologists. It gives one value for chest CT, abdominal CT, and radiographs together. Separate values, measured by a team without a metric of its own, are missing.
- **How well do two radiologists agree who write reports on the same CT?** Their agreement would show which values can be expected of a good system. We found the agreement of radiologists as judges of reports, and not as their authors.
- **How should errors be weighted?** POLAR gives omissions and abnormal findings more weight, with values set by hand. No study of CT reports in our collection derives the weights from consequences for patients.
- **What does GREEN give for a constant normal report on CT?** We found no measured value.
- **Can statements on change be scored?** “The nodule has grown” can be checked only with the earlier scan. GREEN has two error categories for comparisons, and we found no test of them on CT reports.

**To remember.** The first two questions need no new model. A hospital with two willing radiologists and a hundred scans could contribute an answer.

## 10. Check yourself

**Explain**

1.  Why can a correct report receive a lower BLEU-4 than a normal report that misses every finding?
2.  Which errors does the F1 over 18 labels not see? Name three.
3.  Why can a metric agree with radiologists over the reports of many patients and still fail to choose between two reports for one scan?
4.  Why is an exchanged scan a better floor than noise?
5.  (Research) Why does the CRG score give 1/3 to a report that names all findings?

**Estimate**

6.  A reference has four findings. A report names two of them and one that is not there. What is its F1 over the findings?
7.  A report and its reference have 50 words each. The longest common sequence has 45 words. What is ROUGE-L? The one changed word turned “left” into “right”, and the other four are harmless. What does the value say about the error?
8.  A judge finds three correct findings, six correct normal statements, and one omission. What does GREEN’s formula give, with and without the normal statements?
9.  A metric and a radiologist order four reports for one scan. Five of the six pairs agree. What is $\tau_K$?
10. (Research) A system has a recall of 0.60 and a false-positive rate of 0.10 over all findings. What is its CRG?

**Diagnose**

11. System X has a macro F1 of 0.61 in its paper on 1,564 scans, and system Y has 0.59 in another paper on 3,039 scans. The authors of X claim progress. What do you answer?
12. After a change of the prompt, GREEN rises from 0.40 to 0.45. The macro F1 stays at 0.50. What do you look at?
13. A model answers 65% of the questions on a new collection correctly. Its authors conclude that it reads CT scans. Which test is missing?
14. A model has an F1 of 0.31 with the right scans and 0.31 with exchanged ones. What do you know about its reports?

**Decide**

15. You can calculate three numbers for your report generator before a deadline. Which three do you take?
16. A colleague suggests ROUGE-L as the main metric, because the hospital wants reports in its own style. What do you propose?
17. Two systems have F1 values of 0.60 and 0.61 under your own protocol. How do you decide between them?

Answers

1.  BLEU counts common word sequences. A normal report repeats whole sentences of the reference, and a paraphrase does not (§1).
2.  For example the side, the size, the difference between silence and denial, and findings outside the list (§3).
3.  Because the difficulty of the scan determines most of the number of errors. A metric that recognises difficult scans agrees with this number and need not know which report is better (§5).
4.  Noise often destroys the language of the report, so that every metric falls. With a real scan of another patient the report remains fluent, and only its relation to the patient is lost (§6).
5.  Its recall and its false-positive rate are both 1, so $J = 0$, as for a report without findings (§3).
6.  2 × 2 ÷ (3 + 4) = 0.57 (§1).
7.  2 × 45 ÷ (50 + 50) = 0.90. It says nothing about the error, because the changed side weighs as much as each harmless word (§1).
8.  With normal statements 9 ÷ (9 + 1) = 0.90, without them 3 ÷ (3 + 1) = 0.75 (§1, §4).
9.  (5 − 1) ÷ 6 = 0.67 (§5).
10. $J = 0.50$, and 1 ÷ (3 − 1) = 0.50 (§3).
11. The difference of 0.02 is smaller than the 0.065 that one model shows between four teams. Scans and perhaps the average, the labeller, and the inputs differ. One team has to run both systems under one protocol (§3).
12. The number of normal statements and of words per report, and the errors that GREEN lists. The prompt may have brought the layout closer to the reference (§4).
13. The same questions without the scan and with the scan of another patient. Only the difference shows that the scan contributes. It does not show which part of the scan was used, or that a finding was seen (§6, and Lecture 2.3 §4).
14. That this F1 gives no evidence of a relation to the patient. The model may write the frequent findings for everyone, or gains for some findings and patients may cancel losses for others. A comparison patient by patient and finding by finding can show which. An error in the program that passes the image to the model has to be excluded as well (§6).
15. The macro F1 with its description, the same F1 with exchanged scans, and the count of wrong sides and denied findings (§7).
16. To report ROUGE-L as a measure of style, and to choose the system by the findings and the attributes. The layout can be changed afterwards, or by an instruction (§2).
17. Look at the paired interval of the difference (see Lecture 1.3 §4), at the separate counts of step 3, and at the judgement of two radiologists on the same 50 scans. A difference that is not seen does not prove that the systems are equal, because 50 scans show only a clear preference. Take the cheaper system if you fixed beforehand which loss you accept, for the F1 and for the counts of step 3, and if the whole interval of each difference excludes a larger loss. Otherwise the question is open and needs more scans (§7).

## 11. Limits of the evidence

- **Constructed or calculated by us.** The five candidates, their count of errors, and the nine questions. We are not radiologists, and the order of B and C, or of D and E, could be judged differently. The values under GREEN’s formula are no verdicts of GREEN. The simulation of §5 uses a model of ours.
- **Tested by the makers.** In the studies on CT that compare metrics on whole reports, the authors introduce the metric that wins.
- **Small.** AtomiMed’s result for CT rests on 20 abdominal scans and one radiologist, and CT-FineBench’s on 100 reports for each data set and two experts. Neither gives intervals for CT.
- **Written by language models.** The paraphrases and inserted errors of CT-FineBench, and the labels of several studies.
- **Statistical relation, no experiment.** The small value of a finding for GREEN and the advantage of a denial come from a regression over reports of a few systems, most of them variants by the same authors.
- **One example for the spread between papers.** The span of 0.065 for the F1 comes from one model on CT-RATE. Four teams and six values are few, and one team does not name its labeller.
- **Trained once.** The floors of CheapCT come from one training for each variant. For each metric the authors took the training step at which it was highest [Liang et al. 2026b, C.2 Implementation details], which favours the runs with the right scan.
- **Preprints.** Most of the studies on CT, among them the one without a scan, had not been published in a reviewed form in the versions we read.
- **Not read in full.** The original papers on BLEU, ROUGE, and METEOR, and the paper on ARC-CT.

The lecture does not treat statistical tests between two systems (see Lecture 1.3 §4), scores as rewards (see Lecture 4.2 §4), or trials in hospitals (see Lecture 5.2).

Table of evidence

| Result                                                                                        | Source                                                                              | Kind of evidence                                | Cases and conditions                                                                                        |
|:----------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------|:------------------------------------------------|:------------------------------------------------------------------------------------------------------------|
| Scores of five candidates, nine questions, rank correlations                                  | our calculation                                                                     | calculated                                      | constructed scan, own texts and programs                                                                    |
| Paraphrases below reports with errors for four metrics                                        | (Yuan et al. 2026a)                                                                 | preprint, own metric among them                 | references of CT-RATE and the Merlin data set, changed by a language model                                  |
| ROUGE-L +0.117 by layout, +0.024 by findings                                                  | (Lee et al. 2026)                                                                   | preprint, controlled change                     | 3,039 volumes, two variants of one model                                                                    |
| F1 0.565 to 0.630 for one model                                                               | (Myronenko et al. 2026), (Yu et al. 2026), (Liang et al. 2026e), (Liu et al. 2026b) | preprints, four teams                           | CT-RATE, 1,564 to 3,039 volumes                                                                             |
| F1 0.6250                                                                                     | (Lee et al. 2026)                                                                   | preprint, own model                             | 3,039 volumes, interval 0.611 to 0.638, over patients                                                       |
| F1 gap 0.28 to 0.32 with four labellers                                                       | (Maye-Lasserre et al. 2026)                                                         | preprint, own system                            | CT-RATE                                                                                                     |
| GREEN with added normal sentences: chest 0.260 to 0.287, mean of three regions 0.392 to 0.470 | (Baharoon et al. 2025)                                                              | conference paper                                | AMOS-MM, mostly abdomen and pelvis, 400 cases of the validation set, after findings added by a second model |
| GREEN +0.047 by a supplied opening                                                            | (Lee et al. 2026)                                                                   | preprint, controlled change                     | 3,039 volumes, interval 0.042 to 0.053                                                                      |
| GREEN +0.010 for a denial, +0.005 for a correct finding                                       | (Li et al. 2026b)                                                                   | preprint, regression                            | 7,820 reports of five systems, over 14 systems 0.006 with zero in the interval                              |
| GREEN and F1 with different winners                                                           | (Wang et al. 2026h), (Liu et al. 2026b), (Li et al. 2026b), (Liang et al. 2026e)    | preprints, own systems among them               | CT-RATE or its version by region                                                                            |
| Rank correlations on CT                                                                       | (Yuan et al. 2026a), (Wang et al. 2026c), (Yuan et al. 2026b)                       | preprints, own metrics                          | 200 reports, 20 scans, and 300 cases                                                                        |
| GREEN 0.592 on descriptions of lesions                                                        | (Maqbool et al. 2025)                                                               | preprint                                        | PET/CT, 116 pairs, five physicians, errors in measured values, such as the size, not counted                |
| CRIMSON below 0, the value of a normal report, for four systems                               | (Khlaut et al. 2026a)                                                               | preprint, own system among them                 | abdominal CT, 5,125 studies                                                                                 |
| Macro F1 of 0.310 for a constant yes                                                          | (Wang et al. 2026h)                                                                 | preprint                                        | questions on 18 findings, CT-RATE                                                                           |
| F1 0.42 to 0.28, GREEN 0.31 to 0.29 with exchanged scans                                      | (Liang et al. 2026b)                                                                | preprint, one training each                     | nine variants of six encoders, one language model                                                           |
| AUROC 0.645 to 0.823 falling to 0.514 to 0.532                                                | (Wang et al. 2026h)                                                                 | preprint                                        | five models, questions with yes or no                                                                       |
| F1 0.607 and 0.605 with exchanged tokens and the same plan                                    | (Li et al. 2026b)                                                                   | preprint                                        | 200 scans, own system                                                                                       |
| 60.9% without a scan, 68.4% with a viewer, 49.7% for CT-CHAT                                  | (Kilicarslan 2026)                                                                  | preprint, one author, judged by language models | 2,270 questions, 405 volumes                                                                                |

**To remember.** The firmest results here are the simple ones: what a metric cannot see by its construction, and what remains with a wrong scan. The rank order of the metrics on CT is the least certain.

## Further reading

- Yuan et al. (2026): *CT-FineBench*, questions on attributes, with paraphrases, inserted errors, and two experts (Yuan et al. 2026a).
- Wang et al. (2026): *AtomiMed*, comparisons of ten systems within one scan on four kinds of images (Wang et al. 2026c).
- Yuan et al. (2026): *ClinFusion*, a ranking by six radiologists that includes chest CT (Yuan et al. 2026b).
- Ostmeier et al. (2024): *GREEN*, the judge, its error categories, and its test on ReXVal (Ostmeier et al. 2024).
- Li et al. (2026): *ConDiff*, the analysis of what single statements add to GREEN, in its appendix (Li et al. 2026b).
- Lee et al. (2026): *decision-first generation*, separate changes of layout and findings (Lee et al. 2026).
- Liang et al. (2026): *CheapCT*, floors for nine variants of encoders (Liang et al. 2026b).
- Liu et al. (2026): *ORGANIC-3D*, released models with free reports and with the part of the F1 that depends on the patient (Liu et al. 2026b).
- Kilicarslan (2026): questions on chest CT without the CT (Kilicarslan 2026).
- Xu et al. (2025): *RadEval*, one program for many metrics, and agreement within examinations (Xu et al. 2025a).
- Yu et al. (2023): *ReXVal*, the first large comparison of metrics with radiologists (Yu et al. 2023 (RadCliQ, Patterns)).
- Hamamci et al. (2025): *CRG*, the score with a fixed value for constant answers (Hamamci et al. 2025b).
- Yu et al. (2026): *ULTRA*, released systems under one protocol on both lists of volumes (Yu et al. 2026).

## References

- Baharoon et al. 2025. ReXGroundingCT: A 3D Chest CT Dataset for Segmentation of Findings from Free-Text Reports. https://arxiv.org/abs/2507.22030
- Banerjee and Lavie 2005 (METEOR). METEOR: An Automatic Metric for MT Evaluation with Improved Correlation with Human Judgments. https://aclanthology.org/W05-0909/
- Buess et al. 2026 (POLAR). POLAR: Polarity-Aware and Anatomy-Conditioned Radiology Report Evaluation. https://aclanthology.org/2026.emnlp-main.2675.pdf
- Er et al. 2026. Reliable and grounded reporting of any computed tomography scan with FORA. https://arxiv.org/abs/2611.32823
- Hamamci et al. 2024b. Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography. https://arxiv.org/abs/2403.17834
- Hamamci et al. 2025b. CRG Score: A Distribution-Aware Clinical Metric for Radiology Report Generation. https://arxiv.org/abs/2505.17167
- Khlaut et al. 2026a. Jolia: Concept-Level Vision-Language Alignment for 3D CT Contrastive Learning. https://arxiv.org/abs/2606.24570
- Kilicarslan 2026. The Value of the CT in the Scores: A Text-Only Baseline and a Multimodal LLM CT Reader on CT-SpatialVQA. https://arxiv.org/abs/2612.03972
- Kyung et al. 2025b. Region-Aware Multimodal Large Language Model via SlowFast Tokenization and Pseudo-Mask Guidance for 3D CT Report Generation. https://arxiv.org/abs/2506.23102
- Lee et al. 2026. Closing the Perception-Report Gap in Chest CT Reporting through Autoregressive Finding Decisions. https://arxiv.org/abs/2611.36668
- Li et al. 2026b. Positive, Negative, or Unmentioned: Constrained 3D CT Report Generation via Masked Diffusion. https://arxiv.org/abs/2611.38834
- Liang et al. 2026b. When Do Cheap Probes Predict Expensive Training? Probing 3D-CT Encoders for Text Generation. https://arxiv.org/abs/2607.22771
- Liang et al. 2026e. Learning a Rule Bank to Revise 3D CT Reports with Independent Evidence. https://arxiv.org/abs/2611.28281
- Lin 2004 (ROUGE). ROUGE: A Package for Automatic Evaluation of Summaries. https://aclanthology.org/W04-1013/
- Lin et al. 2026a. OmniCT: Towards a Unified Slice-Volume LVLM for Comprehensive CT Analysis. https://arxiv.org/abs/2602.16110
- Lin et al. 2026b. MonteRET: AI Agent Enhancing Multimodal LLMs with Multi-granularity Knowledge Retrieval for Chest CT Report Generation. https://arxiv.org/abs/2607.14264
- Liu et al. 2026b. ORGANIC3D: Grounding 3D CT Vision Language Models in Organ Level Image Text Coupling. https://arxiv.org/abs/2611.23529
- Lu et al. 2026. Beyond Scalar Scores: Exploring LLM-based Metrics for Clinical Significance Evaluation in Radiology Reports. https://arxiv.org/abs/2606.18797
- Maqbool et al. 2025. PETAR: Localized Findings Generation with Mask-Aware Vision-Language Modeling for PET Automated Reporting. https://arxiv.org/abs/2510.27680
- Maye-Lasserre et al. 2026. Generating Reports or Repeating Templates? Measuring and Mitigating Template Collapse in 3D CT Report Generation. https://arxiv.org/abs/2605.30984
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Ostmeier et al. 2024. GREEN: Generative Radiology Report Evaluation and Error Notation. https://arxiv.org/abs/2405.03595
- Papineni et al. 2002 (BLEU). Bleu: a Method for Automatic Evaluation of Machine Translation. https://aclanthology.org/P02-1040/
- Qian et al. 2026 (ACTOR). ACTOR: Agentic CT Reasoning with Radiologist-Aligned Actions. https://aclanthology.org/2026.emnlp-main.2402.pdf
- Wald et al. 2025b. Comprehensive language-image pre-training for 3D medical image understanding. https://arxiv.org/abs/2510.15042
- Wang et al. 2026a. Enhancing Fine-Grained Spatial Grounding in 3D CT Report Generation via Discriminative Guidance. https://arxiv.org/abs/2604.10437
- Wang et al. 2026b. Astra: a generalizable report generation foundation model for 3D computed tomography. https://arxiv.org/abs/2605.31437
- Wang et al. 2026c. AtomiMed: Hierarchical Atomic Fact-Checking for Universal Clinical-Aware Medical Report Evaluation. https://arxiv.org/abs/2606.31292
- Wang et al. 2026d. Decoupling Perception from Generation for Agentic 3D CT Report Generation. https://arxiv.org/abs/2611.29167
- Wang et al. 2026h. Decompose and Describe: Narrowing the Diagnosis-to-Report Gap in 3D CT Report Generation. https://arxiv.org/abs/2611.30458
- Wikipedia, BLEU. BLEU. https://en.wikipedia.org/wiki/BLEU
- Xu et al. 2025a. RadEval: A framework for radiology text evaluation. https://arxiv.org/abs/2509.18030
- Yu et al. 2023 (RadCliQ, Patterns). Evaluating progress in automatic chest X-ray radiology report generation. https://pmc.ncbi.nlm.nih.gov/articles/PMC10499844/
- Yu et al. 2026. ULTRA: A Unified Lifted Transformer for 3D CT Vision-Language Pretraining with 2D X-rays. https://arxiv.org/abs/2612.00288
- Yuan et al. 2026a. CT-FineBench: A Diagnostic Fidelity Benchmark for Fine-Grained Evaluation of CT Report Generation. https://arxiv.org/abs/2604.24001
- Yuan et al. 2026b. ClinFusion: A Vision-Centric Multimodal LLM System for Holistic Medical Understanding. https://arxiv.org/abs/2607.24743
- Zhang et al. 2019. BERTScore: Evaluating Text Generation with BERT. https://arxiv.org/abs/1904.09675
- Zhao et al. 2024. RaTEScore: A Metric for Radiology Report Generation. https://arxiv.org/abs/2406.16845
- Zhuang et al. 2026. A generalizable vision-language CT foundation model for real-world clinical utility. https://arxiv.org/abs/2612.02207
