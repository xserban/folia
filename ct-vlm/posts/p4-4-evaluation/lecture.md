# Evaluating generated CT reports and 3D CT vision–language benchmarks

Source: https://xserban.github.io/folia/ct-vlm/posts/p4-4-evaluation/ · Version 0.8 (2026-12-07) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Maye-Lasserre et al. 2026, Section 1 Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 75 minutes at the default depth. Numbers marked “our derivation” or “our arithmetic” are computed from a stated model or from published counts, not taken from a paper.*

## Introduction

**In short.** Every number in a CT report-generation paper comes from a metric, and most of these metrics were designed and checked on chest X-ray reports, then reused on CT. This lecture asks what each metric measures, how well its scores agree with radiologists, and how much of that agreement survives the move to CT. It then turns to benchmarks for 3D CT vision–language models (VLMs): where their answers come from, whether the questions can be answered without looking at the scan, and whether the test data has already been seen in training. It ends with a protocol for reporting results that a reader can check.

A report generator reads a CT volume and writes a radiology report; a visual question answering (VQA) model answers a question about the volume. Both are judged by comparing their output with a reference written or derived by people. For report generation, the reference is the radiologist’s report, and the comparison is done by a metric: a program that takes the generated report and the reference and returns a number. P1.3 introduced the metrics used on CT-RATE and their protocol caveats. P3.3 showed which errors of generated reports the usual label metrics cannot see. This lecture is about the metrics themselves and the benchmarks built on them.

The problem has three parts. First, a metric can reward the wrong thing: text overlap rewards a report that copies the reference’s wording and gets a finding wrong. CLarGen’s authors observed that CT report generators fine-tuned with standard next-token prediction reach strong BLEU and ROUGE while performing poorly on clinical detection [Maye-Lasserre et al. 2026, Section 1 Introduction]. Second, a metric that agrees with radiologists on chest X-rays may not agree on CT. GREEN, the most widely used language-model judge, was trained on 100,000 report pairs from six chest X-ray datasets [Ostmeier et al. 2024, Section 3.1 Generative Large Language Model, ‘3.1.1 Reference and Synthetic Candidate Rep…]. On 100 CT-CHAT reports scored by two experts, its rank correlation with their ratings was 0.063 [Yuan et al. 2026a, Table 4]. Third, a benchmark can be answerable without the image, or its test cases can overlap the data a model was trained on.

### The running example

We use one reference report throughout, written for this lecture in the style of CT-RATE’s findings sections (it is not a CT-RATE report):

> A 6 mm nodule is seen in the right lower lobe. Coronary artery calcifications are present. There is a small left pleural effusion. A small pericardial effusion is noted. The heart size is normal. No consolidation is seen.

It states four findings (a lung nodule, coronary artery calcification, a left pleural effusion, a pericardial effusion) and two normal statements. Against it we score five candidate reports, also written for this lecture:

- **A. Correct paraphrase.** All four findings and both normal statements, in different words (“Minimal fluid in the left pleural space”).
- **B. Effusion on the wrong side.** The reference with one word changed: “small *right* pleural effusion”. A laterality error.
- **C. Pericardial effusion denied.** The reference with “A small” changed to “No”.
- **D. Normal template.** A report that denies every finding.
- **E. One finding, padded.** The nodule, the two correct normal statements, and three more normal sentences about organs the reference does not mention.

A radiologist would rank A first, then B and C (one clinically significant error each), then E (three findings missed), then D (all four missed). The metrics in §1 to §3 rank them differently, and Figure 1 computes four of them in the page.

### Scope

This lecture covers report metrics (lexical, embedding, label, entity, and language-model judges), how metrics are validated against radiologists, benchmark design for 3D CT VLMs, and leakage, shortcuts, and contamination in evaluation. It does not repeat what other lectures cover: the definitions of AUROC and F1 and the protocol variants on CT-RATE (P1.3), sentence-level faithfulness tests by editing the image (P2.3), the failure modes of generated reports and their remedies (P3.3), and metrics used as reinforcement-learning rewards (P4.2).

## Background: errors, rankings, and meta-evaluation

**In short.** To check a metric, give radiologists a set of generated reports, ask them to count the errors in each, and see whether the metric ranks the reports in the same order. The usual measure of “same order” is Kendall’s τ: take every pair of reports and count how often the metric and the radiologists agree on which one is better. A metric that ranks at random scores about 0; one that always agrees scores 1. Radiologists do not agree with each other perfectly, so the ceiling is below 1. Checking a metric this way is called meta-evaluation, and it is an experiment with its own sample, its own design choices, and its own uncertainty.

### What radiologists count

The reference dataset for this kind of check is ReXVal, built by Yu and colleagues on chest X-rays. Six board-certified radiologists scored how well candidate reports matched the test report [Yu et al. 2023 (RadCliQ, Patterns), Alignment between automated metrics and radiologists], counting errors in six categories: (1) false prediction of finding (false positive), (2) omission of finding (false negative), (3) incorrect location or position of finding, (4) incorrect severity of finding, (5) mention of comparison not present in the reference [Yu et al. 2023 (RadCliQ, Patterns), Alignment between automated metrics and radiologists], and (6) omission of a comparison describing a change from a previous study (Yu et al. 2023 (RadCliQ, Patterns)). Each error is marked clinically significant or not. In the running example, candidate B has one significant location error, C one significant omission (strictly, a denial. ReXVal has no separate category for it), D four omissions, and E three.

ReXVal’s candidates were chosen in a particular way, which matters in §4. For each of 50 test studies, the candidates are metric-oracles: the highest-scoring report from the MIMIC-CXR training set with respect to a particular metric [Yu et al. 2023 (RadCliQ, Patterns), Alignment between automated metrics and radiologists], one per metric, so the candidates are real reports written for other patients, selected because they look similar to the reference. The authors chose this set of reasonably accurate reports so they could study their quality with more precision [Yu et al. 2023 (RadCliQ, Patterns), Alignment between automated metrics and radiologists]. These are not outputs of a report generator.

### Rank correlation

Given $n$ reports with metric scores $x_i$ and error counts $y_i$, a pair $(i, j)$ is *concordant* if the sort order of the two measures agrees [Wikipedia, Kendall rank correlation coefficient, Definition] and discordant if it disagrees. Kendall’s τ is

$$
\tau = \frac{C - D}{n(n-1)/2},
$$

where $C$ and $D$ count concordant and discordant pairs. If the two rankings are the same, the coefficient has value 1 [Wikipedia, Kendall rank correlation coefficient, Properties], and if X and Y are independent and not constant, its expectation is zero [Wikipedia, Kendall rank correlation coefficient, Properties]. A metric should give *higher* scores to reports with *fewer* errors, so papers either correlate the score with the negated error count or report a negative τ. We state the sign each time.

Error counts are small integers, so many pairs are tied. Ties enter neither $C$ nor $D$, and with the plain coefficient (τ_a) even a perfect equality of the two variables leads to a value below 1 [Wikipedia, Kendall rank correlation coefficient, Tau-a]. The τ_b statistic makes adjustments for ties [Wikipedia, Kendall rank correlation coefficient, Tau-b]: it divides $C - D$ by $\sqrt{(n_0 - t_x)(n_0 - t_y)}$, where $n_0$ is the number of pairs and $t_x$, $t_y$ the numbers of pairs tied on each measure (Wikipedia, Kendall rank correlation coefficient). Yu and colleagues use τ_b.

Kendall’s τ is not Pearson’s correlation $r$. For two jointly normal variables with Pearson correlation $\rho$, Greiner’s equality gives $\tau = \tfrac{2}{\pi}\arcsin\rho$ (Wikipedia, Kendall rank correlation coefficient): $\rho = 0.79$ corresponds to $\tau \approx 0.58$ (our arithmetic). A τ and an $r$ of the same size do not describe the same strength of agreement, and a table that puts them side by side compares unlike numbers.

### Meta-evaluation and its ceiling

Checking a metric against experts is called meta-evaluation. Its result depends on which reports are scored (metric-oracles, generator outputs, or reports with errors inserted by a program), which modality, how many studies, and which errors are counted. Its ceiling is inter-reader agreement: GREEN’s Table 6 gives an inter-expert correlation on ReXVal of 0.81 (95% confidence interval 0.78 to 0.83) [Ostmeier et al. 2024, Table 6], while the correlations between individual radiologists span 0.41 to 0.60 [Ostmeier et al. 2024, Section 4.1 Inter-Expert Analysis]. The paper does not define the 0.81 further. Since it is higher than any pairwise value, it is presumably a correlation of readers against the group, not the agreement of two single readers (our reading). Later in the same paper, GREEN’s 0.63 is compared with a range of 0.48 to 0.64 between experts on the same examples [Ostmeier et al. 2024, Section 4.3 Performance on Validation Data Distribution, ‘4.3.1 Expert Error Counts’], which does not match the 0.41 to 0.60 above. Which number is the ceiling depends on the comparison: a metric is compared with the pooled judgement of six readers, so a group-level value is the stricter ceiling, while single readers agree with each other much less.

### Judges and contamination

Two terms recur in the later sections. LLM-as-a-judge is the use of a large language model to grade outputs; Zheng and colleagues examined its limitations, including position, verbosity and self-enhancement biases, and limited reasoning ability [Zheng et al. 2023b, Abstract]. Data contamination is the presence of test data from downstream tasks in the training data of large language models [Golchin and Surdeanu 2023, Abstract]. It is a special case of data leakage, which Kapoor and Narayanan found to be a widespread problem that has led to severe reproducibility failures [Kapoor and Narayanan 2022, Abstract].

## 1. Lexical and embedding metrics

**In short.** The oldest report metrics come from machine translation and summarisation. They count words and word sequences that the generated report shares with the reference, or, in the embedding version, how similar each word’s meaning is to its closest word in the other text. They reward wording, not facts. A report that copies the reference and puts an effusion on the wrong side scores near the maximum; a correct report in different words scores near the minimum. On CT reports this has been measured directly: such metrics give higher scores to reports with inserted errors than to faithful paraphrases.

### Counting shared words

An n-gram is a run of $n$ consecutive words. BLEU, introduced for machine translation (Papineni et al. 2002 (BLEU)), counts the n-grams of the candidate that also occur in the reference, with each word’s count clipped to its count in the reference [Wikipedia, BLEU, Algorithm], so that repeating a matching word does not help. This gives a modified precision $p_n$ for each $n$. BLEU-4 combines $n = 1$ to 4 as a weighted geometric mean of the modified n-gram precisions, multiplied by the brevity penalty [Wikipedia, BLEU, Final formula]:

$$
\text{BLEU} = \text{BP}\cdot \exp\Big(\sum_{n=1}^{4} \tfrac14 \log p_n\Big), \qquad \text{BP} = \min\big(1, e^{\,1 - r/c}\big),
$$

where $c$ and $r$ are the lengths of candidate and reference. The penalty exists because precision alone rewards short outputs; it punishes short candidates and not long ones [Wikipedia, BLEU, Brevity penalty]. BLEU is precision-based: it asks how much of the candidate is in the reference, not how much of the reference is in the candidate.

ROUGE comes from summarisation (Lin 2004 (ROUGE)). ROUGE-L takes the longest common subsequence of words (words in the same order, not necessarily adjacent) of length $L$, and combines $P = L/c$ and $R = L/r$ into an F-measure. METEOR (Banerjee and Lavie 2005 (METEOR)) aligns single words, allowing stems and synonyms, and combines precision and recall with a penalty for fragmented alignments.

None of these knows that “left” and “right” differ more than “small” and “minimal”, or that “No” before “pericardial effusion” reverses the sentence. The AtomiMed authors write that lexical metrics are semantically blind, assigning near-identical scores to *no pleural effusion* and *pleural effusion* [Wang et al. 2026c, Section 1 Introduction].

**Figure 1.** **Five candidate reports for one reference.** BLEU-4 and ROUGE-L are computed from the texts. Label F1 uses a toy keyword labeller over five findings (the four positive ones and consolidation, which every report negates) that ignores side, as CT-RATE’s labels do. The GREEN-style score is matched findings over matched findings plus significant errors, with errors found by the same toy rules. All four are computed in the page by our code, not by the published implementations, and the texts are written for this lecture. The wrong-side report (B) and the denied-effusion report (C) score above 0.9 on BLEU-4 and ROUGE-L, while the correct paraphrase (A) scores 0.05 and 0.31, and the normal template (D) outscores it on both. The toggle shows what happens when the judge counts matched normal statements as matched findings: the template and the padded report (E) gain.

### The running example

Figure 1 scores the five candidates. With our sentence-level BLEU-4 (smoothed so that a missing 4-gram does not zero the score), the paraphrase A scores 0.05 and the wrong-side report B 0.93 (our computation). ROUGE-L gives 0.31 and 0.97. The ordering is reversed against a radiologist’s, and the normal template D, which misses every finding, scores 0.25 and 0.58, above the paraphrase on both. Lexical metrics are not useless for this reason: averaged over many reports, a model that writes more of the reference’s words often also writes more of its findings. But the score of one report says little about its correctness, and two models with the same score can differ in what they get wrong.

### Embedding similarity

BERTScore replaces exact matching with similarity of contextual embeddings. Every token of both texts is embedded by a pretrained language model. For recall, each reference token is matched to its most similar candidate token by cosine similarity, and the reverse for precision. The authors use greedy matching, where each token is matched to the most similar token in the other sentence, and combine precision and recall into an F1 [Zhang et al. 2019, Section 3 BERTScore, ‘BERTScore’].

Two properties matter for reports. First, in practice the scores fall in a limited range, potentially because of the learned geometry of contextual embeddings [Zhang et al. 2019, Section 3 BERTScore, ‘Baseline Rescaling’]. The authors note that this does not affect ranking but makes the score less readable [Zhang et al. 2019, Section 3 BERTScore, ‘Baseline Rescaling’], and offer an optional rescaling against a baseline. A BERTScore of 0.88 without rescaling can be a poor match. Second, “right” and “left” have similar embeddings in the same context, so the wrong-side sentence still matches well.

The CT and 3D literature shows both. Med3DVLM’s authors report that their model and M3D-LaMed achieve similar BERTScores (88.11 against 88.46) [Xin et al. 2025, Section 4.2 Radiology Report Generation, ‘4.2.1 Quantitative Performance Evaluation’] while METEOR improves from 14.38% to 36.42% [Xin et al. 2025, Section 4.2 Radiology Report Generation, ‘4.2.1 Quantitative Performance Evaluation’]. The dataset is M3D-Cap [Xin et al. 2025, Table 2], captions of 3D images from many body regions. In a brain tumour MRI study (not CT), MedGemma 1.5 has a BERTScore of 0.859 and a pathology F1 of 0.413 [Barone et al. 2026, Table in IV-D Evaluation Metrics], while Med3DVLM has 0.836 and 0.119 [Barone et al. 2026, Table in IV-D Evaluation Metrics]: a BERTScore difference of 0.023 against a pathology F1 difference of 0.29. The same authors note that misidentifying the lesion side minimally affects BLEU but constitutes a critical clinical error [Barone et al. 2026, IV-D Evaluation Metrics].

### Paraphrases and inserted errors on CT

CT-FineBench gives the most direct CT test. Its authors built two variants of CT-RATE reference reports with a language model: rewrites with different phrasing, sentence structures and synonyms, strictly preserving all clinical facts [Yuan et al. 2026a, Section 5.2 Main Results on Baseline Models, ‘Paraphrased Report’] (CT-RATE-pos), and “near-perfect” but factually incorrect reports made by introducing fine-grained clinical errors into the references [Yuan et al. 2026a, Section 5.2 Main Results on Baseline Models, ‘Adversarial Report’] (CT-RATE-neg), limited to attribute errors such as location or size [Yuan et al. 2026a, Section 5.2 Main Results on Baseline Models, ‘Adversarial Report’]. A metric that measures correctness should score the paraphrases higher.

| Metric (CT-FineBench, Table 3) | Paraphrase (pos) | Inserted errors (neg) | CT-CHAT output |
|----|----|----|----|
| BLEU-2 | 28.0 [Yuan et al. 2026a, Table 3] | 70.0 [Yuan et al. 2026a, Table 3] | 29.0 [Yuan et al. 2026a, Table 3] |
| ROUGE-L | 34.3 | 75.3 | 35.6 |
| BERTScore | 89.5 | 95.0 | 87.5 |
| RadGraph | 22.2 | 42.9 | 21.5 |
| RaTEScore | 77.3 | 76.2 | 65.2 |
| GREEN | 56.1 | 19.2 | 35.8 |
| CT-FineBench | 74.5 | 39.1 | 15.8 |

BLEU-2, ROUGE-L, BERTScore, and RadGraph F1 all score the error-injected reports higher than the faithful paraphrases (Yuan et al. 2026a). RaTEScore barely separates them. GREEN and the authors’ own question-answering score separate them in the right direction. The test is partly built to favour metrics that read facts: the paraphrases change wording and the errors do not, so word overlap is at its least informative, but a metric of correctness has to handle exactly that case.

### Implementation choices

The same metric name can denote different computations. The RadEval authors note that there is no open-source repository that reproduces the different factuality-focused metrics, whose scores can vary with implementation choices [Xu et al. 2025a, Section 1 Introduction], including the BERTScore model, layer, and rescaling, and that variants of the RadGraph F1 metric diverge depending on how they judge the correctness of entities and relations [Xu et al. 2025a, Section 1 Introduction]. BLEU itself is computed at corpus level (counts summed over all reports) in the original and at sentence level with smoothing in many toolkits, and BLEU-1 to BLEU-4 differ. A BLEU from one paper and a BLEU from another are comparable only if the code is the same.

#### Results in the papers (research level)

CLarGen’s Table 1 shows the gap on CT-RATE: CT-CHAT has a ROUGE-L of 0.382 [Maye-Lasserre et al. 2026, Table 1] and a macro F1 of 0.189, CLarGen a ROUGE-L of 0.298 [Maye-Lasserre et al. 2026, Table 1] and a macro F1 of 0.486. The same CLarGen configuration appears in Table 5 as pathology-guided retrieval, with F1 0.486 [Maye-Lasserre et al. 2026, Table 5]. The model with the lower ROUGE-L finds more than twice as many findings. On ReEvalMed, a chest X-ray test of whether a metric both flags significant errors and tolerates harmless rewording, BLEU’s average accuracy is 19.0% [Lu et al. 2026, Table 2], and RaTEScore’s synthetic test finds that BLEU scores a synonymous rewrite above an antonymous one in 0.119 of cases [Zhao et al. 2024, Table 5] (the last column of the table), against 0.670 for RaTEScore [Zhao et al. 2024, Table 5].

## 2. Clinical-efficacy, entity, and attribute metrics

**In short.** Instead of comparing words, one can turn both reports into a list of findings and compare the lists. The simplest version uses a fixed set of findings, each present or absent, and computes F1. It sees omissions and invented findings but not side, size, or severity, and the way it is averaged decides whether rare findings count. Accuracy over such labels is dominated by the many findings that are absent in both reports. The CRG score corrects for this: a report that says nothing and a report that says everything both get 1/3. Richer versions extract entities and relations, or ask questions about each finding’s attributes.

### Labels from reports

Liu and colleagues proposed scoring a generated chest X-ray report by the concordance of CheXpert disease-state labels between the ground-truth and generated reports [Liu et al. 2019, Section 1 Introduction], arguing that transplanting natural language generation techniques onto this task only guarantees the reports to look real rather than to predict right [Liu et al. 2019, Section 1 Introduction, ‘Clinical Relevance’]. The general recipe: a labeler reads each report and assigns a present / absent label for each of $K$ findings. The labels of the generated report are compared with those of the reference as predictions against truth. On CT-RATE, the labeller is a RadBERT model with 18 findings (P1.3). CT-RATE’s labeller infers unmentioned findings as normal [Hamamci et al. 2025b, Section 2.1 CRG Score: A Distribution-Aware Metric], so a report that denies a finding and one that omits it are scored alike, and no label records side (P3.3).

For the running example, label F1 is 1.00 for both the paraphrase A and the wrong-side report B, 0.86 for C (three of four findings), 0.40 for E, and 0 for the template D (Figure 1). It fixes the reversal of §1 and is blind to B’s error.

These scores also depend on the labeller. CLarGen’s authors re-extracted the labels of the same reports using three independently developed model families: Qwen3-30B-A3B-Instruct, Gemini-flash-lite and Claude Opus 4.8 [Maye-Lasserre et al. 2026, Section 5.5 Robustness to Label Extractors]. CLarGen’s advantage over CT-CHAT held, from 0.493 against 0.206 with RadBERT [Maye-Lasserre et al. 2026, Table 3] to 0.495 against 0.172 with Claude Opus 4.8 [Maye-Lasserre et al. 2026, Table 3]. The gain is stable. The absolute F1 of CT-CHAT moves between 0.172 and 0.222 across the four extractors (Qwen3-30B-Instruct gives the highest). Two models scored with different labellers cannot be compared at that resolution.

### Averaging, accuracy, and true negatives

With $K$ findings and $N$ scans there are $NK$ (scan, finding) decisions. Several averages are common. Micro F1 pools the true and false positives and negatives over all decisions; macro F1 computes the positive-class F1 per finding and averages with equal weight. “Weighted F1” has two meanings. Across findings, it weights each finding’s positive-class F1 by its number of positives, so common findings dominate. Within one finding, weighted F1 averages the F1 of the positive and the negative class, weighted by their sizes, so for a rare finding the easy negative class dominates. NV-Reason-CT’s authors note that on CT-RATE some papers average prevalence-weighted positive- and negative-class F1, whereas others report positive-class F1 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’]: CT-CLIP’s published mean F1 of 0.7069 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’] is of the second kind, and the same checkpoint re-evaluated with positive-class macro F1 gives 0.3976 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’]. In Rad-VL-JEPA’s protocol, micro F1 pools all volume–finding decisions; precision, recall and macro F1 are unweighted means over the 18 findings [Wang et al. 2026d, B.4 Report Generation]. Micro F1 and support-weighted F1 are dominated by common findings, binary weighted F1 by true negatives; macro F1 gives a rare finding the same weight as a common one. CT-CHAT’s micro F1 is 0.294 and its macro F1 0.174 [Wang et al. 2026d, Table 2] in that table (Wang et al. 2026d): it does better on common findings.

Accuracy counts true negatives as correct decisions. Most (scan, finding) pairs are negative, so accuracy is high for any model that rarely writes findings. The CRG authors summarise: accuracy often overestimates performance due to inflated true negatives, and recall may reward overgeneration [Hamamci et al. 2025b, Section 1 Introduction], and when most labels are negative, accuracy becomes uninformative [Hamamci et al. 2025b, Section 2 Methodology]. On the Merlin dataset’s findings sections, scored with one evaluation framework, the Merlin model has macro F1 9.7% and accuracy 87.5% [Suprijadi et al. 2026, Table 7] and Jolia 23.8% and 87.5% [Suprijadi et al. 2026, Table 7]. Accuracy does not separate them at all.

### The CRG score

Hamamci and colleagues designed the CRG score to evaluate only clinically relevant abnormalities explicitly described in reference reports [Hamamci et al. 2025b, Abstract] and to be distribution-aware (Hamamci et al. 2025b). Let $T$ be the number of (scan, finding) decisions and $A = \text{TP} + \text{FN}$ the number that are positive in the reference. The derivation starts from two requirements. True negatives earn nothing in the raw score $s$ below (they enter only through the weight $w$). And the two extremes must yield equal scores: an empty report [Hamamci et al. 2025b, Section 2.1 CRG Score: A Distribution-Aware Metric] (all findings absent) and an exhaustive one (all present). With a reward $w$ per true positive, a penalty $w$ per false negative (the authors assume the reward for a TP equals the penalty for an FN [Hamamci et al. 2025b, Section 2.1 CRG Score: A Distribution-Aware Metric]), and a penalty of 1 per false positive, the empty report scores $-wA$ and the exhaustive one $wA - (T - A)$. Setting them equal gives

$$
w = \frac{T - A}{2A}, \qquad s = w\,\text{TP} - w\,\text{FN} - \text{FP}, \qquad S_{\max} = wA, \qquad \text{CRG} = \frac{S_{\max}}{2S_{\max} - s}.
$$

The final map puts the score in a fixed range: this formulation yields CRG = 1/3 for trivial solutions (always normal or always abnormal), with higher values indicating better clinical performance [Hamamci et al. 2025b, Section 2.2 Final Metric: Normalized CRG Score]. A perfect report has $s = S_{\max}$ and CRG = 1.

**Worked example.** CT-CHAT on the CT-RATE validation set has TP 2224, FN 8311, FP 3081, TN 41086 and CRG 0.368 [Hamamci et al. 2025b, Table 2]. So $T = 54{,}702$, $A = 10{,}535$, $w = 44{,}167 / 21{,}070 = 2.096$, $S_{\max} = 22{,}084$, $s = 2.096 \times (2224 - 8311) - 3081 = -15{,}841$, and CRG $= 22{,}084 / (44{,}168 + 15{,}841) = 0.368$ (our arithmetic, matching the table).

**A simpler form.** Dividing through by $wA$ and using \$T - A = \$ the number of negatives, the formula reduces to

$$
\text{CRG} = \frac{1}{3 - 2\,\text{TPR} + 2\,\text{FPR}} = \frac{1}{3 - 2J},
$$

where TPR is the pooled sensitivity, FPR the pooled false-positive rate, and $J = \text{TPR} - \text{FPR}$ is Youden’s index (our derivation). For CT-CHAT, TPR $= 0.211$, FPR $= 0.070$, and $1/(3 - 0.422 + 0.140) = 0.368$. Three consequences follow. CRG does not depend on prevalence once sensitivity and false-positive rate are fixed, which is what “distribution-aware” achieves. It ranges from 0.2 ($J = -1$) to 1, with 1/3 at $J = 0$, so any report that is no better than chance at separating positives from negatives scores 1/3. And it is computed on counts pooled over all findings, so, like micro F1, it is dominated by common findings (our reading; the paper does not discuss pooling).

**Figure 2.** **Accuracy, F1, and CRG as prevalence changes.** For each model, sensitivity and false-positive rate are fixed at the pooled values from the CRG paper’s Table 2 (CT-RATE validation set, CT-RATE labeller), and prevalence is varied. For the four models, whose false-positive rates are small, accuracy stays close to 1 − prevalence and approaches 1 − FPR (above 0.93) as prevalence falls, so at low prevalence all models look good. F1 rises with prevalence. CRG is flat. The dotted line marks the pooled prevalence of the published counts, 19.3%. The trivial reports (always normal, always abnormal) score 1/3 at every prevalence. Our computation from the published counts.

Figure 2 shows the three scores against prevalence. The four published models have CRG between 0.335 (RadFM) [Hamamci et al. 2025b, Table 2] and 0.368 (CT-CHAT) (Hamamci et al. 2025b), that is, $J$ between 0.012 and 0.141 (our arithmetic): all four are close to the trivial floor. Their accuracy ranges from 0.786 to 0.812 (CT2Rep) [Hamamci et al. 2025b, Table 2], a ranking that does not match CRG’s.

The authors name the main limitation themselves: CRG is evaluated only on binary abnormality labels from the CT-RATE labeller [Hamamci et al. 2025b, Section 2.3 Applications and Limitations], so it inherits everything the labeller cannot see.

### Entities and relations

A finer representation keeps more of the report. RadGraph annotates radiology reports with entities (anatomy and observations, the latter marked present, absent, or uncertain) and relations between them. RadGraph F1 compares the entity and relation sets extracted from the two reports. Delbrouck and colleagues used it as a training signal, the RadGraph reward, to improve the factual completeness and correctness of generated reports [Delbrouck et al. 2022, Abstract]. The original annotations are of chest X-ray reports. RadGraph-XL consists of 2,300 radiology reports annotated with over 410,000 entities and relations by board-certified radiologists [Delbrouck et al. 2024 (RadGraph-XL), Abstract], and includes data from four anatomy–modality pairs: chest CT, abdomen/pelvis CT, brain MR and chest X-rays [Delbrouck et al. 2024 (RadGraph-XL), Abstract]. RadEval’s authors note the general bound: graph-based scoring remains limited by the accuracy of the underlying parser and the quality of the training data [Xu et al. 2025a, Section 2.2 Clinical Concept-Based Metrics].

RaTEScore extracts entities of five types and compares them by embedding similarity. It is robust against medical synonyms and sensitive to negation expressions [Zhao et al. 2024, Abstract]: a negated abnormality is its own type, ‘Non-Abnormality’ [Zhao et al. 2024, Section 2.2 Medical Named Entity Recognition]. Matches are weighted by a learnable 5 × 5 affinity matrix between the five entity types [Zhao et al. 2024, Section 2.4 Scoring Procedure], because the similarity between two ‘Abnormality’ entities is of much greater importance than between two ‘Non-abnormality’ entities [Zhao et al. 2024, Section 2.4 Scoring Procedure], and the final score is the harmonic mean of the two directions, following the F1 format [Zhao et al. 2024, Section 2.4 Scoring Procedure]. In CT-FineBench’s test above, RaTEScore scores paraphrases and error-injected reports almost equally (77.3 against 76.2): it reads findings and their negation, but the inserted errors were in attributes such as size and location.

### Questions about attributes

The newest metrics ask questions. CT-FineBench is a benchmark built from CT-RATE and Merlin to evaluate the fine-grained factual consistency of CT reports [Yuan et al. 2026a, Abstract]. For each positive finding of the reference, a language model writes questions about its existence and its attributes (location, size, density, and so on); only the finding–attribute pairs of the positive findings of a report are used [Yuan et al. 2026a, Section 3.2 Benchmark Construction, ‘Question-Answer Pair Construction’]. The generated report is asked the same questions, and a comparison module assigns a score of 0, 0.5 or 1 [Yuan et al. 2026a, Section 3.3 Evaluation Procedure, ‘Answer Comparison’] per answer. Construction and scoring use Qwen3-Max [Yuan et al. 2026a, Section 3.4 Implementation Details]. The score is recall-like: findings the generated report invents are not asked about.

AtomiMed checks both directions. Its authors decompose reports into atomic clinical facts at the disease level and the attribute level, including location, morphology and severity [Wang et al. 2026c, Abstract]. In the reference-to-generated direction (recall), each disease question from the reference is posed against the generated report; in the reverse direction (precision), each question from the generated report is posed against the reference [Wang et al. 2026c, Section 2.2 Agentic Cross-Validated Assessment]. Attribute verification is conditioned on disease-level agreement [Wang et al. 2026c, Section 2.2 Agentic Cross-Validated Assessment], and the two levels are combined via equal-weight averaging [Wang et al. 2026c, Section 2.2 Agentic Cross-Validated Assessment]. One edge case matters for CT: when both reports state no disease, the score is set to 1 to avoid penalising true normal studies [Wang et al. 2026c, Section 2.2 Agentic Cross-Validated Assessment]. In the running example, AtomiMed’s design would score B correct on the disease level and wrong on the location attribute, which is the distinction a radiologist makes; CT-FineBench would score it the same way, and would not penalise E’s extra normal sentences.

#### Reading the averaging in the papers (research level)

The definitions above favour macro F1 over weighted F1 and accuracy when rare findings matter. NV-Reason-CT’s authors recommend macro F1 for that reason: macro F1 gives rare and common abnormalities equal weight, while CRG further accounts for label prevalence and is not increased by abundant true negatives [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘5.1.2 CT-RATE report generation’]. Our derivation qualifies the second half. CRG is unchanged by prevalence when sensitivity and false-positive rate are held fixed. But with TP, FN, and FP fixed, adding true negatives lowers the false-positive rate and so raises CRG, whereas F1 does not use true negatives at all. And because CRG pools counts, it gives common findings more weight than macro F1 does. A model that improves on a rare finding may move macro F1 noticeably and CRG hardly at all.

The CRG paper’s Table 2 also reports F1, precision, recall, and accuracy beside the counts. These do not equal the pooled values from the same counts (CT-CHAT’s pooled recall is 0.211, the table gives 0.158. Pooled accuracy for CT2Rep is 0.803, the table gives 0.812. Our arithmetic), so they were averaged in some other way, which the paper does not state.

## 3. Language-model judges

**In short.** A language model can read both reports and list the clinical errors, as a radiologist would. GREEN does this with a small model trained to imitate GPT-4’s error lists on chest X-ray reports, and turns the list into a score between 0 and 1. Judges can see side, severity, and negation, which label metrics miss, although on generated CT reports one study found GREEN scoring a denied finding no lower than an omitted one. They also have weaknesses of their own: they can be gamed by padding a report with correct normal sentences, they may treat harmless rewording as an error, they cost far more to run, and the ones trained on chest X-rays agree much less with experts on CT.

### GREEN

GREEN is a report-generation metric that uses the natural language understanding of language models to identify and explain clinically significant errors in candidate reports [Ostmeier et al. 2024, Abstract]. Its training data came from GPT-4: the authors selected 100,000 reference and candidate report pairs from six public chest X-ray datasets [Ostmeier et al. 2024, Section 3.1 Generative Large Language Model, ‘3.1.1 Reference and Synthetic Candidate Rep…] and tasked GPT-4 to identify and categorise differences across six clinically defined categories [Ostmeier et al. 2024, Section 3.1 Generative Large Language Model, ‘3.1.1 Reference and Synthetic Candidate Rep…], then fine-tuned smaller open models on GPT-4’s outputs. The six categories follow ReXVal’s: false finding (a), missing finding (b), wrong location (c), wrong severity (d), and two about comparisons with prior studies (e, f). The model writes its analysis as text, and error counts are parsed from the output with regular expressions [Ostmeier et al. 2024, Section 3.2 GREEN Score].

The score is

$$
\text{GREEN} = \frac{\#\text{matched findings}}{\#\text{matched findings} + \sum_{i \in \{a,\dots,f\}} \#\text{clinically significant errors}_i},
$$

if the number of matched findings is above 0, otherwise 0; so GREEN is bounded between 0 and 1 [Ostmeier et al. 2024, Section 3.2 GREEN Score]. The authors describe it as one that rewards matched findings, balancing the penalties for clinically significant errors by an inverse structure [Ostmeier et al. 2024, Section 3.2 GREEN Score]. Insignificant errors are counted and reported but do not enter the score.

On the running example, a GREEN-style score that finds errors (a) to (c) (our toy version in Figure 1) gives the paraphrase 1.00, the wrong-side and denied-effusion reports 0.83 each (five matched, one error), the padded report 0.50, and the template 0.33. Four of these numbers (all but the paraphrase) depend on a choice the formula leaves open: whether correct *normal* statements (“The heart size is normal”) count as matched findings. If they do, the template D gets two matches and four errors, 2/6 = 0.33, instead of 0; if they do not, B and C fall to 3/4 = 0.75 and E to 1/4 = 0.25 (our computation). Switch the toggle in Figure 1 to see the difference.

### Gaming by normal sentences

That choice can be exploited. The authors of a 3D CT report generator for the AMOS-MM challenge describe *naive normality*: they scan through the generated report and add a normality finding to organs or conditions not mentioned in it [Baharoon et al. 2025, ¶20]. Their method has two steps. The first, binary questioning about common findings [Baharoon et al. 2025, ¶16], answers yes/no questions for each scan and adds the results to the report; it raised GREEN from 0.366 to 0.392 [Baharoon et al. 2025, t4]. Naive normality, added on top, increased the average GREEN score by 8% [Baharoon et al. 2025, ¶34], which in their Table 4 is from 0.392 to 0.470, about 8 points on the 0–1 scale and a 20% relative gain (our arithmetic). Together the two steps raised GREEN from 0.366 to 0.470 [Baharoon et al. 2025, ¶9]. The method reached second place on the hidden test set of the MICCAI 2024 AMOS-MM challenge [Baharoon et al. 2025, ¶9]. The same authors report that naive normality decreased the text-similarity metrics and did not affect RaTEScore [Baharoon et al. 2025, ¶34]. Appending normal sentences adds no information about the patient, and a metric that rewards it measures something other than diagnostic content. It works because CT reference reports state many normal organs that a generator may omit, so a boilerplate list of normal sentences matches many of those statements and adds matched findings, while sentences about organs the reference does not mention only lower text overlap. Candidate E does the same on a small scale: its two normal statements that the reference also makes raise the toy judge from 0.25 to 0.50, and its three sentences about unmentioned organs lower BLEU-4 and ROUGE-L.

A judge can also fail to separate a denial from an omission. In ConDiff’s analysis of CT reports, 71% of the statements in the reference reports of RadGenome-ChestCT are negatives [Li et al. 2026b, Section 1 Introduction]. Its authors regress GREEN and RaTEScore on the number of statements of each type across 7,820 validation reports from five systems [Li et al. 2026b, Section 4.4 Analysis, ‘False negations in existing metrics’], with leaving the finding unmentioned on the same CT as the reference level. Scores are on a 0–100 scale. A false negation, a denial of a present finding, comes with a GREEN higher by 1.0 (95% interval 0.2 to 2.0), no less than stating a present X, which raises it by 0.5 [Li et al. 2026b, Appendix D Evaluation Details, ‘Metric regression’]. The authors conclude that on generated reports, denying a present finding scores higher than leaving it unmentioned [Li et al. 2026b, Section 4.4 Analysis, ‘False negations in existing metrics’]. The estimate is not firm. In the same regression over 14 systems, the false-negation coefficient for GREEN is 0.6 with an interval of −0.1 to 1.3 [Li et al. 2026b, Table 14], which includes zero. And the judge can detect the error when nothing else changes: in controlled edits of reference reports, GREEN penalises the false negation by 3.5 more than leaving the finding unmentioned [Li et al. 2026b, Appendix D Evaluation Details, ‘Controlled edits’], and the authors write that GREEN therefore detects the contradiction in these clean edits, unlike on the generated reports [Li et al. 2026b, Appendix D Evaluation Details, ‘Controlled edits’]. So the result concerns generated reports, where a denial usually comes with other correct sentences, and not GREEN’s ability to see a contradiction. The coefficients are associations over five systems, at least three of them the authors’ own variants, on one dataset. The text read for this lecture does not name the GREEN model.

### Other judges

The other judges differ in what they ask the language model to do.

- *CheXprompt* is a GPT-4-based metric for factual accuracy, for which its authors demonstrate parity with expert evaluation [Chaves et al. 2024, Abstract]. It detects and categorises six types of clinically relevant errors [Xu et al. 2025a, Section 2.4 Generative and LLM-Based Evaluation Metrics].
- *FineRadScore* gives the minimum number of line-by-line corrections required to go from the candidate to the ground-truth report [Huang et al. 2024, Abstract], each with a severity rating. It was built for generated chest X-ray reports [Huang et al. 2024, Abstract].
- *RadFact* assesses the factuality of each sentence of a generated report against the corresponding reference sentences [Xu et al. 2025a, Section 2.4 Generative and LLM-Based Evaluation Metrics].
- *POLAR* addresses two complaints about the earlier metrics: that they are polarity-blind, scoring abnormal findings the same as normal ones despite their different clinical risk profiles [Buess et al. 2026 (POLAR), Section 1 Introduction], and that generative judges are slow, impractical to scale or to use as reward signals in reinforcement learning [Buess et al. 2026 (POLAR), Section 1 Introduction]. It is an encoder that regresses scores for findings by polarity, conditioned on anatomy [Buess et al. 2026 (POLAR), Section 1 Introduction], so scoring needs one forward pass rather than generated text, trained on about 80K reference–candidate pairs spanning chest X-ray, CT and MRI [Buess et al. 2026 (POLAR), Section 1 Introduction], labelled by a larger language model that the authors treat as a teacher rather than ground truth [Buess et al. 2026 (POLAR), Section 3.3 Polarity-Aware Error Analysis]. Its weights encode clinical priorities explicitly: abnormal findings, false positives and false negatives weigh 2, normal findings 0.5 and attribute errors 1 [Buess et al. 2026 (POLAR), Section 4.3 Inference and Scoring], and omissions are penalised more than hallucinations [Buess et al. 2026 (POLAR), Section 4.3 Inference and Scoring]. Down-weighting normal findings is a direct defence against naive normality.

AtomiMed (§2) is also a judge: a 235-billion-parameter model (Qwen3-235B-A22B is the backbone for both decomposition and verification [Wang et al. 2026c, Section 3.1 Experiment Settings, ‘Implementation and Evaluation Protocol’]) answering structured questions (Wang et al. 2026c).

### Known biases of judges

Language-model judges have been studied outside medicine. Position bias is when a language model (LLM) favours certain positions over others [Zheng et al. 2023b, Section 3.3 Limitations of LLM-as-a-Judge]: in pairwise comparison with swapped order, one judge gave consistent results in 23.8% of cases and favoured the first answer in 75.0% [Zheng et al. 2023b, Table 2]. Verbosity bias is when a judge favours longer responses, even if they are not as clear, high-quality or accurate [Zheng et al. 2023b, Section 3.3 Limitations of LLM-as-a-Judge]. The same study found that strong judges such as GPT-4 reach over 80% agreement with human preferences, the same level as agreement between humans [Zheng et al. 2023b, Abstract], and suggested calling the judge twice with the order swapped and declaring a win only when an answer is preferred in both orders [Zheng et al. 2023b, Section 3.4 Addressing limitations]. Report metrics compare a candidate with a reference rather than two candidates, so position bias is less direct, but verbosity bias is the general form of naive normality.

A judge can also be too strict. Lu and colleagues evaluate metrics on ReEvalMed, a chest X-ray benchmark introduced by Li and colleagues [Lu et al. 2026, Section 2 Preliminary, ‘ReEvalMed benchmark’], with 400 report pairs drawn from MIMIC-CXR [Lu et al. 2026, Section 2 Preliminary, ‘ReEvalMed benchmark’] in two halves: 200 pairs where the candidate has a clinically significant error and 200 where it has only a harmless variation. They find a widespread discrimination bias: models detect errors but also over-penalise harmless rephrasings [Lu et al. 2026, Abstract], and point out that a scalar score cannot distinguish clinically significant errors from insignificant ones, as both may incur the same penalty [Lu et al. 2026, Section 2 Preliminary, ‘Task formulation’]. For each score-based metric, the authors sweep all thresholds and pick the one that maximises the worse of the two accuracies [Lu et al. 2026, Section 3.3 Meta-Evaluation, ‘Score-based metrics’], on the same 400 pairs, so these are optimistic operating points. GREEN reaches 53.5% on discrimination and 41.5% on robustness [Lu et al. 2026, Table 2], and FineRadScore 86.5% and 68.5% [Lu et al. 2026, Table 2], here run with GPT-5.1 [Lu et al. 2026, Section 3.2 Experimental Setup, ‘Baselines’]. Among the score-based metrics, only CRIMSON, a MedGemma judge fine-tuned on 140K report pairs with GPT-5 severity labels [Lu et al. 2026, Section 3.2 Experimental Setup, ‘Baselines’], is both high and balanced (75.0% and 80.5%) [Lu et al. 2026, Table 2]. Among the eight general and medical language models prompted as judges, Claude Sonnet 4.5 is the only one strong on both (91.5% and 84.0%) [Lu et al. 2026, Section 3.4 Results, ‘LLM-as-Evaluators detect errors but over-penalize harmless…’], and only with one-pass prompting; with two passes its robustness falls to 51.0% [Lu et al. 2026, Table 3]. Most judges are strongly imbalanced, and GREEN, the most widely used language-model judge, is weak on both in this chest X-ray test.

### From chest X-ray to CT

The judges above were trained or validated mostly on chest X-ray reports, and the evidence for CT is thin and mostly negative.

- GREEN’s own paper tests out of domain on 15 pairs of reference and candidate reports from an abdominal CT dataset [Ostmeier et al. 2024, Section 5.2 OOD External Abdominal CT dataset], with GPT-4’s error counts as the reference. Zero-shot, GREEN’s count of significant errors differs from GPT-4’s by 5.31 on average [Ostmeier et al. 2024, Section 5.3 Out-of-Chest X-ray Experiments], against an average of 9.19 significant errors per pair [Ostmeier et al. 2024, Table 8]. The authors then built a multimodality set like the chest X-ray one but without access to report generators for every modality [Ostmeier et al. 2024, Section 5.1 Out-of-Chest X-ray Dataset]: 50,000 candidate reports made by four edit methods [Ostmeier et al. 2024, Section 5.1 Out-of-Chest X-ray Dataset] (reordering, removing, and pairing sentences, and GPT-4 inserting errors), labelled by GPT-4 and combined with the chest X-ray data [Ostmeier et al. 2024, Section 5.1 Out-of-Chest X-ray Dataset]. After fine-tuning on it, the difference falls to 3.12 [Ostmeier et al. 2024, Section 5.3 Out-of-Chest X-ray Experiments]. This is a small error-count check against GPT-4, not a correlation with radiologists.
- The CRG authors write that GREEN, trained on X-ray reports, generalises poorly to CT [Hamamci et al. 2025b, Section 2 Methodology].
- In AtomiMed’s pairwise study, GREEN’s Kendall τ falls from 0.6481 on X-ray to 0.3283 on CT and 0.1513 on MRI [Wang et al. 2026c, Section 3.2 Main Results, ‘Pairwise Preference and Clinical Awareness’]. Each modality has 20 cases and one radiologist’s preferences (§4).
- In CT-FineBench’s human study on CT-RATE, GREEN’s Kendall correlation with two experts’ ratings is 0.063 (§4) (Yuan et al. 2026a).
- POLAR’s authors state that human evaluation is primarily restricted to chest X-ray, while CT and MRI experiments are limited to distillation fidelity on synthetic data [Buess et al. 2026 (POLAR), Section 5.1 Evaluation Datasets andMetrics]: on CT, it is checked against its teacher, not against radiologists.

RadEval’s version is a smaller model trained on the same kind of data: its authors fine-tuned a compact Gemma-2B model on the original GREEN data along with an additional 50,000 annotated report pairs spanning CT, MRI and ultrasound [Xu et al. 2025a, Appendix B Refined GREEN Metric]. Whether this restores agreement with radiologists on chest CT has not been measured in the papers we read.

#### Cost (research level)

The RadEval authors summarise the practical limits of GPT-based judges as high computational cost, deployment barriers due to model size or proprietary APIs, and potential inconsistencies in output; clinical applications also raise data privacy concerns [Xu et al. 2025a, Section 2.4 Generative and LLM-Based Evaluation Metrics]. Cost matters most when a metric is used as a training reward, which needs one score per sampled report per step. P4.2 covers that use. Open judges such as GREEN and POLAR can run locally, which removes the privacy concern but not the domain gap.

## 4. Agreement with radiologists

**In short.** Papers that propose a metric report its rank correlation with radiologists, almost always on chest X-ray data, and usually on one dataset of 50 studies. The same metric gets different correlations in different papers on that same dataset. The correlation also depends on which pairs of reports are compared: across different patients, a metric can look good merely because it recognises which cases are hard; within one patient’s candidate reports, the question is whether it picks the better report, and the numbers are much lower. On CT, the few direct measurements find weak agreement for most metrics.

### The ReXVal numbers

ReXVal’s design (§Background) gives 200 metric-oracle reports [Yu et al. 2023 (RadCliQ, Patterns), Composite metric RadCliQ] for 50 studies, each with six radiologists’ error counts (Yu et al. 2023 (RadCliQ, Patterns)). Yu and colleagues correlated metric scores with the number of radiologist-reported errors, using Kendall’s tau b [Yu et al. 2023 (RadCliQ, Patterns), Alignment between automated metrics and radiologists]. Later papers report correlations on the same dataset:

| Metric | Yu et al. 2023 | GREEN paper (Table 6) | AtomiMed (Table 2) |
|----|----|----|----|
| BLEU | 0.462 [Yu et al. 2023 (RadCliQ, Patterns), Alignment between automated metrics and radiologists] | 0.35 [Ostmeier et al. 2024, Table 6] | 0.383 (BLEU-4) [Wang et al. 2026c, Table 2] |
| BERTScore | 0.511 [Yu et al. 2023 (RadCliQ, Patterns), Alignment between automated metrics and radiologists] | 0.49 [Ostmeier et al. 2024, Table 6] | 0.521 [Wang et al. 2026c, Table 2] |
| RadGraph F1 | 0.515 [Yu et al. 2023 (RadCliQ, Patterns), Alignment between automated metrics and radiologists] | 0.57 [Ostmeier et al. 2024, Table 6] | 0.585 [Wang et al. 2026c, Table 2] |
| ROUGE-L | not reported | 0.56 [Ostmeier et al. 2024, Table 6] | 0.570 [Wang et al. 2026c, Table 2] |
| GREEN | — | 0.63 [Ostmeier et al. 2024, Table 6] | 0.626 [Wang et al. 2026c, Table 2] |
| RaTEScore | — | — | 0.520 [Wang et al. 2026c, Table 2] |

Yu’s column is τ_b against total errors (significant and insignificant). The GREEN paper’s Table 6 is also against total errors, with 95% intervals. AtomiMed does not say which errors it uses. BLEU moves from 0.35 to 0.46 across papers, more than the gap between many metrics in any one column. Part of the cause is visible in the methods: Yu and colleagues computed BLEU-2 [Yu et al. 2023 (RadCliQ, Patterns), Textual-based and natural language generation performance metrics] with a BERTScore based on distilroberta-base (Yu et al. 2023 (RadCliQ, Patterns)), AtomiMed reports BLEU-4, and GREEN’s Table 6 states neither the BLEU order nor the RadGraph variant. Sentence against corpus computation and different BERTScore models and RadGraph variants (§1) may account for the rest. The RaTEScore paper reports 0.527 on ReXVal [Zhao et al. 2024, Section 4.2 Results in ReXVal dataset], but with a type-weight matrix fine-tuned on its own long-report training set [Zhao et al. 2024, Section 4.2 Results in ReXVal dataset]. AtomiMed reports 0.520 without stating which type-weight matrix it used.

GREEN’s Table 6 lists an inter-expert value of 0.81 [Ostmeier et al. 2024, Table 6] as the ceiling. Individual radiologists agree with each other at 0.41 to 0.60 (Background). GREEN’s authors add a caution about the whole exercise: the total error count fails to differentiate between error significance, compares scores on different scales, and newly proposed scores may overfit to this benchmark design [Ostmeier et al. 2024, Section 4.3 Performance on Validation Data Distribution, ‘4.3.1 Expert Error Counts’]. One more point from their paper: the unweighted total error count of GREEN correlates 0.79 with radiologists’ total error counts [Ostmeier et al. 2024, Section 4.3 Performance on Validation Data Distribution, ‘4.3.1 Expert Error Counts’]. That 0.79 is for GREEN’s error count, not for the GREEN score (0.63).

### Pooled and within-study correlation

A pooled τ compares every pair of reports, including pairs from different patients. Some cases are harder than others: a scan with many findings produces reports with more errors, and many metrics also give lower scores to long, complex references. A metric that only recognises hard cases will then correlate with error counts without being able to tell a better report from a worse one for the same scan. The within-study (blocked) τ compares only reports of the same study, which is the comparison a metric is used for when choosing between models.

**Figure 3.** **Pooled and within-study τ_b in a simulated meta-evaluation.** Fifty studies with three candidate reports each. The readers’ error count grows with the study’s difficulty and falls with the candidate’s quality. The metric score is a mixture of the two plus noise, weighted by the sliders. With the metric following only the study, pooled τ_b is about 0.65 and within-study τ_b about 0: the metric looks well aligned and cannot rank candidates. With the metric following only the candidate, pooled τ_b drops to about 0.23 and within-study τ_b rises to about 0.64. Simulated data from our model. The numbers change with the random seed.

The RadEval authors report both. Their expert set has 208 studies, each with exactly three annotated candidate reports [Xu et al. 2025a, Section 6 RadEval Expert Dataset, ‘Dataset’], written by three report generators, and they compute a pooled τ_b against total significant errors that ignores study grouping, and a blocked within-study τ_b with block-bootstrap confidence intervals [Xu et al. 2025a, Section 6 RadEval Expert Dataset, ‘Methods’]. Here negative values mean agreement (higher score, fewer errors):

| Metric | Pooled τ_b | Within-study τ_b |
|----|----|----|
| GREEN | −0.183 [Xu et al. 2025a, Table 2] | −0.195 [Xu et al. 2025a, Table 2] |
| BLEU | +0.034, not significant [Xu et al. 2025a, Table 2] | −0.153 [Xu et al. 2025a, Table 2] |

The table lists further metrics: SRR-BERT (a label metric with 55 findings), RadCliQ (Yu et al.’s regression of four metrics onto error counts), RadEvalBERTScore (BERTScore with an encoder the RadEval authors trained on radiology text), and CheXbert (label similarity from a chest X-ray report labeller). Pooled, GREEN, SRR-BERT, RadCliQ and RadEvalBERTScore show meaningful negative correlations, ROUGE, BERTScore, RadGraph and BLEU are not significant, and CheXbert is misaligned [Xu et al. 2025a, Section 6 RadEval Expert Dataset, ‘Results’]. Within studies, GREEN, BERTScore and BLEU are top for total significant errors, and no metric tracks total insignificant errors [Xu et al. 2025a, Section 6 RadEval Expert Dataset, ‘Results’]. All magnitudes are around 0.2, a third of the ReXVal values. The candidates are generator outputs of similar quality for the same scans, which is harder to rank than metric-oracle reports from other patients. In RadEval’s blocked calculation, studies in which either the metric’s scores or the error counts are all tied are excluded (leaving 159 of 208 blocks for GREEN and 89 for BLEU), so the two rows do not use the same studies. Dropping the studies where BLEU ties on all three candidates also removes cases where BLEU failed to separate them. (Figure 3 instead sums concordant and discordant pairs over all within-study pairs.) This is still chest X-ray data: RadEval’s authors note that current evaluations focus primarily on English chest X-ray reports from US institutions [Xu et al. 2025a, Limitations].

### Evidence on CT

Two studies compare standard report metrics with expert ratings of CT reports.

**CT-FineBench’s human study.** The authors randomly sampled 100 generated reports from CT-RATE (generated by CT-CHAT) and Merlin (generated by Merlin); two experts independently rated the factual accuracy of each report on a 10-point scale relative to the ground-truth report [Yuan et al. 2026a, Section 5.3 Correlation Result]. Kendall correlations with the experts’ ratings on CT-RATE:

| BLEU-2 | ROUGE-L | BERTScore | RadGraph | RaTEScore | GREEN | CT-FineBench |
|----|----|----|----|----|----|----|
| 0.353 [Yuan et al. 2026a, Table 4] | 0.115 [Yuan et al. 2026a, Table 4] | 0.262 [Yuan et al. 2026a, Table 4] | 0.137 [Yuan et al. 2026a, Table 4] | 0.320 [Yuan et al. 2026a, Table 4] | 0.063 [Yuan et al. 2026a, Table 4] | 0.378 [Yuan et al. 2026a, Table 4] |

On Merlin’s reports GREEN reaches 0.179 and CT-FineBench 0.306 (Yuan et al. 2026a). The best metric, the authors’ own, reaches 0.38. BLEU-2 is second. GREEN is lowest. All 100 reports come from one model, so this is a within-model comparison across patients, closer to the pooled than to the within-study design. The study does not report agreement between the two experts.

**AtomiMed’s pairwise study.** The authors randomly sampled 20 cases each from IU-Xray (X-ray), AMOS (CT), RadGenome (MRI) and KMVE (ultrasound) [Wang et al. 2026c, Section 3.1 Experiment Settings, ‘Evaluation Benchmarks and Paradigms’], generated reports with 10 models, and had one board-certified radiologist review the 10 models’ outputs for all 80 cases to establish a human preference gold standard [Wang et al. 2026c, Section 3.1 Experiment Settings, ‘Implementation and Evaluation Protocol’]. A metric is then scored by how often it orders pairs of reports as the radiologist does (ACC) and by Kendall’s τ against the radiologist’s ranking. On CT, AtomiMed reaches 84.33% and τ = 0.74 [Wang et al. 2026c, Table 3], GREEN 47.14% and τ = 0.33 [Wang et al. 2026c, Table 3]. “ACC” here is this pairwise ordering accuracy, not the accuracy of fact checking. The CT data are abdominal (AMOS), and the gold standard is one reader on 20 cases. No inter-reader ceiling is possible with one reader.

A third study validates one judge rather than comparing metrics: for ActiveCTR-Bench, three board-certified radiologists scored 90 open-ended chest CT predictions on the same five-dimension rubric as a GPT-5.5 judge, with per-dimension Pearson correlations from 0.764 to 0.942 [Qian et al. 2026 (ACTOR), D.5 LLM-Judge Human Agreement], lowest for faithfulness and hallucination (Qian et al. 2026 (ACTOR)). The two metric studies above each propose a metric and validate it on data they designed, and both find that their metric does best. Neither has the size of ReXVal or reports confidence intervals for the correlations.

#### Reading a correlation table (research level)

Four questions decide whether a reported correlation transfers to a new use. Which reports were scored: metric-oracles, generator outputs, or programmatically edited references? Generator outputs are what a metric will be used on. Which pairs: pooled across patients, or within study? Model comparison is within study. Which errors: total, significant only, or a rating scale? And how many readers, with what agreement among themselves? A τ of 0.6 on 200 metric-oracle chest X-ray reports, pooled, against total errors, is evidence for a different question than “does this metric pick the better of two CT reports for the same scan”. RaTEScore’s authors raise a further design point: ReXVal’s protocol counts six types of errors uniformly, without accounting for variations in report length [Zhao et al. 2024, Section 4.2 Results in ReXVal dataset]. CT reports are longer than chest X-ray impressions, and a count of errors grows with length.

## 5. Benchmarks for 3D CT vision–language models

**In short.** Benchmarks for 3D CT VLMs test report writing, question answering, error detection, grounding of findings in the volume, and retrieval. They differ most in where the correct answer comes from. Many derive it from the report text with a language model, so the benchmark inherits whatever the report says and leaves out. A few derive it from the image, for instance from segmentation masks, which makes it checkable but ties it to the segmenter. Before comparing scores, check the ground-truth source, the answer format and its scorer, whether the questions were tested without images, and exactly which scans make up the test set.

### What the benchmarks test

In the table, VQA is visual question answering and LLM a large language model.

| Benchmark | Task | Correct answer comes from | Scale |
|----|----|----|----|
| CT-RATE, Merlin (P1.3) | report generation | radiologist reports | CT-RATE validation: 1,564 studies |
| M3D-VQA (M3D-Bench) | VQA | LLM-generated question–answer pairs from diagnostic reports [Bai et al. 2024, Section 3.2 Instruction-Response Pair Data, ‘3.2.1 VQA Data’] | 8 tasks in M3D-Bench [Bai et al. 2024, Section 5 Evaluation and Benchmark] |
| DeepTumorVQA | staged VQA with tools | annotations and measurements | 476K questions, 42 subtypes, 9,262 volumes [Chen et al. 2026a, Abstract] |
| ActiveCTR-Bench | VQA and agentic reasoning | masks for localisation and measurement; CT-RATE labels, reports and masks for the other five tasks [Qian et al. 2026 (ACTOR), A.1 Benchmark Setup] | 7 tasks, 7,112 items [Qian et al. 2026 (ACTOR), Abstract] |
| CT-FineBench | attribute QA on reports | language-model (LLM) questions from reference reports | 44,268 QA pairs from 6,646 reports [Yuan et al. 2026a, Section 4.2 Benchmark Statistics] |
| OmniMRG-Bench | attribute QA on reports | LLM decomposition of reports | over 178K QA pairs [Wang et al. 2026c, Section 2.3 OmniMRG-Bench] |
| MedErr-CT | error detection and correction | edited reports | six error categories, three task levels [Kyung et al. 2025a, Abstract] |
| ReXGroundingCT | finding segmentation from text | manual 3D masks | 3,142 non-contrast chest CTs from CT-RATE [Baharoon et al. 2025, Abstract] |
| BIMCV-R | text–volume retrieval | paired reports | 8,069 CT volumes with reports [Chen et al. 2024a, Abstract] |

Most rows derive the answer from report text. A question generated from the report “small left pleural effusion” can ask for the side and the size, but not the volume in millilitres, and if the radiologist did not mention a finding, no question is asked about it. ActiveCTR-Bench’s authors make the point about the field: existing benchmarks predominantly derive ground truth from report text and focus on perception-level tasks [Qian et al. 2026 (ACTOR), Section 2 RelatedWork].

### Answers from the image

ActiveCTR-Bench derives part of its answers from the volume: localisation from lobe masks and measurement from mask volumes, while reference answers for the other tasks are anchored in CT-RATE reports and labels as well as masks and metadata [Qian et al. 2026 (ACTOR), A.2 Benchmark Provenance and Radiologist Audit]. TotalSegmentator extracts anatomy masks for 104 structures from the raw CTs, providing visual ground truth such as lesion volumes, lobe masks and organ-level changes [Qian et al. 2026 (ACTOR), Section 3.2 Data Pipeline]. A language model writes the question from mask features and report context, and answers are cross-checked against rule-based ground truth computed from mask voxels, such as lesion volume from segmentation and lobe membership from spatial coordinates [Qian et al. 2026 (ACTOR), Section 3.2 Data Pipeline]. This makes the answer checkable. It also makes it an answer about TotalSegmentator’s output: an error of the segmenter becomes an error of the benchmark, undetected.

The same paper’s agent has a tool, `measure_lesion`, which leverages TotalSegmentator masks for volumetric computation [Qian et al. 2026 (ACTOR), GRPO Configuration]. On the measurement task, the agent scores 98.6% against 59.4% for GPT-5.4 [Qian et al. 2026 (ACTOR), Section 5.2 Main Results]. When a tool and the ground truth are computed by the same segmenter, the tool’s answer agrees with the ground truth by construction, including where both are wrong (our reading. The paper does not discuss it). The comparison is also unequal in input: baselines receive single-turn pre-rendered best-view images, while the agent explores CT volumes through multi-turn tool calls [Qian et al. 2026 (ACTOR), Section 5.1 Setup]. The 98.6% measures the system with its tool; it does not show that the model reads volumes better than GPT-5.4 would with the same tool. The paper’s own ablation makes the point: without `measure_lesion`, the agent’s Measurement accuracy falls to 54.9% [Qian et al. 2026 (ACTOR), D.1 Agentic SystemPrompt], below single-turn GPT-5.4. The authors also give the tools to prompted open-source baselines in an appendix. GPT-5.4 is not among them.

### Single scores and breakdowns

DeepTumorVQA’s authors argue that existing medical VQA benchmarks collapse their capabilities into a single accuracy score, obscuring where and why models fail [Chen et al. 2026a, Abstract]. Splitting by stage, they find that reliable quantitative measurement is the primary bottleneck [Chen et al. 2026a, Abstract]. AtomiMed’s attribute breakdown, over its benchmark of X-ray, CT, MRI, and ultrasound reports, says the same for reports: all models score markedly higher on morphology (6.0–13.2) yet degrade sharply on severity (1.3–5.9) and size (1.0–6.9) [Wang et al. 2026c, Section 3.2 Main Results, ‘Granular Performance Analysis via AtomiMed’]. A single average hides which capability is missing.

### The test cohort

Even on the same dataset, the test set is not always the same. NV-Reason-CT’s authors use the corrected validation manifest, which removes 37 non-chest volumes and retains 3,002 cases while preserving all 1,564 validation studies [Myronenko et al. 2026, Section 4.1 Datasets]. The removed volumes were predominantly head CTs [Myronenko et al. 2026, Table 2]. Other papers use the historical 3,039-reconstruction manifest or evaluate one image–report pair for each of the 1,564 studies [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation], so the authors report the cohort and evaluation unit for each result rather than treating these protocols as interchangeable [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation]. AtomiMed’s Table 1 reports CT-RATE results on 3,039 cases, the historical manifest (Wang et al. 2026c).

#### Leaderboards (research level)

A public leaderboard with a private test set is the standard defence against tuning on the test set. For chest X-rays, ReXrank incorporates ReXGradient, the largest test dataset with 10,000 studies, and three public datasets [Zhang et al. 2024c, Abstract]. ReXGradient is a large-scale private dataset [Zhang et al. 2024c, Section 1 Introduction], and ReXrank employs 8 different metrics [Zhang et al. 2024c, Section 2 Overview]. For CT, ReXGroundingCT allocates 2,992 scans for training, 50 for public validation, and 100 held privately for a public leaderboard [rajpurkarlab/ReXGroundingCT, You need to agree to share your Hugging Face information to access this dataset]. Its training masks are partial, its evaluation masks complete: the validation and test sets required exhaustive labelling of all visible instances of each finding [Baharoon et al. 2025, Section 2.4 Annotation]. A private test set protects against tuning; it does not protect against the test scans having been in someone’s training data (§6).

## 6. Leakage, shortcuts, and contamination

**In short.** A benchmark score can be high for reasons other than the skill it is meant to measure. Questions can often be answered from the wording alone, because the language model knows what is common. A report generator can score well without looking at the scan, by writing the typical report. The test data can also have been seen during training, either directly (a CT benchmark built from the same public dataset the model was trained on) or through the web-scale text a language model was pretrained on. Each has a check: run the model without the image, compare with a floor that has no access to the patient, and trace where every test case came from.

### Answerable without the image

Chen and colleagues found two problems in general multimodal benchmarks: visual content is unnecessary for many samples; the answers can be inferred from the questions and options, or from the world knowledge embedded in language models [Chen et al. 2024e, Abstract]. For instance, GeminiPro achieves 42.9% on the MMMU benchmark without any visual input [Chen et al. 2024e, Abstract]. And unintentional data leakage exists in the training of language models and vision–language models [Chen et al. 2024e, Abstract]: Sphinx-X-MoE gets 43.6% on MMMU without images, 17.9 points above its language-model backbone [Chen et al. 2024e, Abstract], Mixtral-8x7B, which scores 25.7% [Chen et al. 2024e, Table 3], so multimodal training taught the model answers it then gave without seeing the image (Chen et al. 2024e). For their benchmark MMStar, samples that could be answered by more than 2 of 8 language models are excluded [Chen et al. 2024e, Section 1 Introduction]. In medicine, ProbMed pairs each question with adversarial versions, and state-of-the-art models perform worse than random guessing on diagnosis questions [Yan et al. 2024, Abstract] under this probing (Yan et al. 2024).

A blind test removes the image and runs the model. ActiveCTR-Bench builds it into construction: Qwen2.5-VL-7B runs in text-only mode with 8 rollouts and no images, removing samples answerable without visual evidence [Qian et al. 2026 (ACTOR), Section 3.2 Data Pipeline]; samples exceeding task-specific text-only accuracy thresholds are discarded, with τ = 0.6 for 4-way multiple choice and τ = 0.7 for 3-way multiple choice and yes/no questions [Qian et al. 2026 (ACTOR), Section 3.2 Data Pipeline]. In the training-data pipeline, of 183K generated samples, 108K are retained [Qian et al. 2026 (ACTOR), Section 3.2 Data Pipeline] and turned into training trajectories. The 7,112 benchmark items are separately verified for vision necessity [Qian et al. 2026 (ACTOR), Abstract]. When three board-certified radiologists audited 210 benchmark items [Qian et al. 2026 (ACTOR), A.2 Benchmark Provenance and Radiologist Audit], 8.6% were judged partially inferable from clinical context [Qian et al. 2026 (ACTOR), A.2 Benchmark Provenance and Radiologist Audit], the highest error rate of the six audit criteria (Qian et al. 2026 (ACTOR)).

This filter is a statistical test with a small sample. Let an item have probability $p$ of being answered correctly from text alone. With $n$ independent rollouts, the number correct $k$ is binomial, and the item is kept if $k/n \le \tau$:

$$
P(\text{kept}) = \sum_{k=0}^{\lfloor \tau n \rfloor} \binom{n}{k} p^k (1-p)^{n-k}.
$$

With $n = 8$ and $\tau = 0.6$ (keep if at most 4 of 8 correct), an item answered from text 85% of the time survives with probability 0.021, and a four-option item the model can only guess (p = 0.25) survives with probability 0.97 (our arithmetic). For an item at $p = 0.6$, the survival probability is 0.41: items that the text makes moderately easy pass in large numbers. And the filter is specific to its filter model: an item that Qwen2.5-VL-7B cannot answer blind may be answerable by a larger language model. The authors retain open-ended tasks because their ground truth contains mask-derived quantitative information [Qian et al. 2026 (ACTOR), Section 3.2 Data Pipeline]. Those were not filtered.

**Figure 4.** **A text-only filter as a binomial test.** The curve is the probability that an item survives, as a function of how often the language model answers it correctly without the image, for the chosen number of rollouts and ActiveCTR-Bench’s thresholds. The two dots are a guessable item (at chance) and a text-answerable item (correct 85% of the time). The readout applies the filter to a benchmark in which a chosen share of items are text-answerable, and gives blind accuracy before and after. More rollouts make the cut sharper. Our model: two kinds of item and independent rollouts. Real items have a spread of $p$.

### A blind run on a CT benchmark

CT-SpatialVQA has 9,077 report-derived spatial questions on 1,601 chest CT volumes from CT-RATE [Kilicarslan 2026, Section 1 Introduction]. A recent preprint ran a general-purpose language model on it in two ways, one that sees only the question text and one that can open each volume through a small viewer, and judged both, together with the released predictions of published 3D models, with one jury of three language models that did not know which system wrote an answer. On 2,270 questions from 405 volumes, the model without the CT scores 60.9%, and CT-CHAT, the best published model, scores 49.7% under the same jury [Kilicarslan 2026, Abstract]. The 60.9% is the run that saw all of a volume’s questions together, as CT-CHAT did not; the run that saw each question alone scores 59.0% [Kilicarslan 2026, Table 1]. Access to the CT viewer raises jury-scored accuracy by 7.4 percentage points (95% CI 5.6–9.3) [Kilicarslan 2026, Abstract].

The author’s reading is that the blind model answers mostly from the question’s own words and from where findings usually lie [Kilicarslan 2026, Section 4 Discussion, ‘What a score measures’]. One measurement behind it: of the open-ended questions the blind run answered correctly, in 381 of 842 (45%) at least half of the answer’s content words are already in the question [Kilicarslan 2026, Section 3.2 Where the text-only answers come from]. The scan matters most where a finding is not in its usual place. For one-sided findings whose side no other question on the volume names, the blind run names the correct side for 33% of left-sided findings and the run with the viewer for 62% [Kilicarslan 2026, Section 3.3 Viewer access helps most for findings in unusual locations]. One published model was re-run with and without its image. In that re-run the question-only run scores 52.6% and the released predictions 49.7% [Kilicarslan 2026, Section 3.4 CT-CHAT with and without the image], and with the image CT-CHAT scores 55.3%, a gain of 2.7 points (95% CI 1.1–4.4), against 7.4 for the Opus reader [Kilicarslan 2026, Section 3.4 CT-CHAT with and without the image]. The gain of 2.7 is from the question-only re-run, not from the released 49.7%.

The paper states its limits: (i) it evaluated two of eight shards, and each condition ran once [Kilicarslan 2026, Section 4 Discussion, ‘Limitations’], (ii) the viewer marks the patient’s left and right, so part of the gain on side questions may come from this help rather than from reading the image alone [Kilicarslan 2026, Section 4 Discussion, ‘Limitations’], (iii) the prompts ask for one report-style sentence, which may suit the jury better [Kilicarslan 2026, Section 4 Discussion, ‘Limitations’], and (iv) the ground truth comes from reports. The jury is three jurors: Claude Sonnet 5.5, Claude Haiku 5.5 and a locally run Qwen3-8B [Kilicarslan 2026, Section 2 Methods, ‘Jury’], so two of the three come from the same model family as the model tested. The author also makes no claim about how the released predictions were produced [Kilicarslan 2026, Section 3.4 CT-CHAT with and without the image]. On the first shard (1,135 questions), the blind run scores 61.8% (grouped) against 49.9% for CT-CHAT and 29–43% for the other published models [Kilicarslan 2026, Section 3.1 Text alone scores 61%; access to the CT viewer adds 7 points]. Only CT-CHAT was judged on all 2,270 questions. It is one benchmark, one model, and one jury, from a preprint. It is consistent with the earlier remark that a blind filter is specific to its filter model, but the paper ran no smaller blind model, so the link is this lecture’s inference.

### Floors for report generation

For reports, the analogous test replaces the scan. CheapCT’s authors re-score each trained model with its CT tokens replaced two ways [Liang et al. 2026b, Section 5.5 The floor control]: noise tokens with the same mean and variance, and tokens from another patient (shuffle). With another patient’s scan, averaged over the encoders they test with a Llama-3.1-8B report generator, the floor is clinical-efficacy F1 (CE-F1, a label F1 from a RadBERT classifier. The paper does not state the averaging) 0.28 and GREEN 0.29 [Liang et al. 2026b, Table 2]. One of their trained models, BTB3DGridAvg, scores CE-F1 0.31 and GREEN 0.25 [Liang et al. 2026b, Table 2] on the real scans (Liang et al. 2026b). A GREEN of 0.29 is reachable by writing a plausible report for the wrong patient, and a real model can score below it. (In the appendix, the authors also give each encoder’s own floors. BTB3DGridAvg’s shuffle floor equals its real scores.) A paper that reports a GREEN score without the corresponding floor leaves the reader unable to tell how much of it depends on the scan. P2.3 discusses image-editing tests at the level of sentences. The floors here are the coarsest version.

### Contamination of the language model

Large language models are pretrained on web text, which can include public benchmarks. The worst kind of data contamination happens when a language model is trained on the test split of a benchmark and then evaluated on the same benchmark [Sainz et al. 2023, Abstract]. The extent of the problem is unknown, as it is not straightforward to measure [Sainz et al. 2023, Abstract], and contamination causes an overestimation of the performance of a contaminated model [Sainz et al. 2023, Abstract]. One detection method prompts the model with the dataset name, the split, and the beginning of a test instance; an instance is flagged as contaminated if the model’s output exactly or nearly matches the rest of the reference [Golchin and Surdeanu 2023, Abstract]. For CT, the concern is the reports and question sets. CT-RATE’s reports are public, M3D’s questions were generated from public reports, and both can be in the pretraining text of a later language model. The MMStar result above, where multimodal training raised a model’s blind accuracy, is the visible symptom.

### Contamination inside the CT ecosystem

Most CT benchmarks are built from a few public datasets, mainly CT-RATE, and most CT VLMs are trained on the same datasets. This creates overlaps that no one intends.

- **Attribute schemas from all splits.** CT-FineBench’s authors use the whole target dataset including train set and test set for attribute definition, to obtain a more comprehensive view of the attribute schema [Yuan et al. 2026a, Section 3.4 Implementation Details]. The schema is a list of attribute types, not answers, so the leak is small. But a model trained on CT-FineBench attributes has seen the test set’s vocabulary.
- **Training on a benchmark’s sibling data.** Rad-VL-JEPA’s training data include ReXGroundingCT finding lists and CT-FineBench attributes [Wang et al. 2026d, Section 4.1 Experimental setup, ‘Implementation’], and its attribute results are scored on the released validation questions with a Qwen3-32B judge [Wang et al. 2026d, B.1 Visual Perception]. For the tables behind their ablation and reinforcement-learning comparisons (Tables 5 and 6), the authors state that these are single-seed, pre-editor results on the previously explored validation cohort [Wang et al. 2026d, C.2 Evidence Acquisition Across Query Model Sizes]. The disclosure matters because the validation cohort was used during development.
- **Derived datasets and their source split.** ReXGroundingCT’s scans were selected sequentially in groups by increasing CT-RATE ID [Baharoon et al. 2025, Section 2.1 Source Data], and the dataset card’s example file name is `train_1741_b_2.nii.gz` [rajpurkarlab/ReXGroundingCT, You need to agree to share your Hugging Face information to access this dataset], a CT-RATE training-split name. The papers we read do not state from which CT-RATE split the 100 private test scans come. If they are CT-RATE training scans, every model trained on CT-RATE has seen their reports, which name the findings to be segmented (our inference from the stated selection, to be checked against the data).
- **Retrieval within the training set.** Report-retrieval methods must exclude the test patient. Rad-VL-JEPA’s retrieval ranks training-set reports, excluding those from the same patient [Wang et al. 2026d, Section 3.1 Perception: Rad-VL-JEPA, ‘Inference’]. CT-RATE has several reconstructions per study and several studies per patient, so a split by volume rather than by patient leaks.

### Shortcuts

All of the above are cases of shortcut learning. Geirhos and colleagues define shortcuts as decision rules that perform well on standard benchmarks but fail to transfer to more challenging testing conditions, such as real-world scenarios [Geirhos et al. 2020, Abstract]. A normal template is a shortcut for label accuracy, padding with normal sentences a shortcut for GREEN, text priors a shortcut for VQA, and a tool that shares the ground truth’s segmenter a shortcut for measurement. Each check in §7 targets one of them.

## 7. An evaluation protocol

**In short.** No single metric is adequate for CT reports. A result a reader can check reports several metrics of different kinds, states exactly how each was computed and on which scans, compares against floors that have no access to the patient, and shows per-finding and per-attribute results instead of one average. Benchmarks should state where their answers come from and whether their questions were tested without images. The list below collects these points with the section that motivates each.

### Averaging, blind tests, and label extractors

Three recommendations follow from the papers above. Each holds, with the qualifications below.

1.  *Report positive-class macro F1 alongside AUROC, never weighted F1 or accuracy alone.* Accuracy and per-finding binary weighted F1 are dominated by true negatives (CT-CLIP’s 0.7069 against 0.3976, §2), and macro F1 is the average that does not let common findings dominate. On Merlin’s findings, accuracy of 87.5% sits beside a macro F1 of 9.7% (§2). CRG can be reported beside macro F1, read as a function of pooled sensitivity and false-positive rate (§2).
2.  *Enforce blind-test vision necessity and counterfactual grounding.* Two qualifications apply. A blind filter with few rollouts lets through many partly text-answerable items, and it is specific to its filter model (§6, Figure 4). For report generation, the equivalent is a shuffle floor, which CheapCT measures (§6). Counterfactual organ erasure and side swaps are covered in P2.3.
3.  *Audit stability across label extractors and use cleaned manifests.* CLarGen’s gain is stable across four extractors while the absolute F1 moves by about 0.05 (§2), and the corrected CT-RATE manifest removes 37 non-chest volumes (§5). The manifest used should be named in every table, since published comparators use both.

### A checklist

For a report-generation result:

- **Several kinds of metric.** At least one label metric (macro F1 over named findings, with the labeller named), one metric that sees attributes or location (an attribute question-answering score, or GREEN’s location and severity counts reported separately), and lexical metrics only as a description of style (§1, §2).
- **Implementation.** The code and version of every metric. For BLEU, the n-gram order and corpus or sentence level. For BERTScore, the model, layer, and whether scores are rescaled. For a judge, the model, prompt, and decoding settings (§1, §3).
- **Normal statements.** For any judge that counts matched findings, report whether correct normal statements count, or report the score with them excluded. This closes the naive-normality gap (§3).
- **Floors.** The same model with noise and shuffled scans, scored with every metric (§6).
- **Breakdown.** Per-finding F1 and per-attribute scores, not only averages (§5).
- **Cohort.** The exact manifest and evaluation unit (volume or study), and whether settings were chosen on the reported split (§5, §6).
- **Uncertainty.** Seeds or bootstrap intervals over studies. With 1,564 studies and rare findings, differences of one or two F1 points are often within noise (P1.3).

For a benchmark:

- **Ground-truth source.** Report text, a language model’s reading of the report, a segmenter, or a person, and which version (§5).
- **Blind test.** Accuracy of strong language models with no image, reported by task (§6).
- **Provenance.** The source dataset and split of every test case, and the overlap with common training sets (§6).
- **Scorer.** For open answers, the judge model and its agreement with experts on a sample (§3, §4).

For a new metric:

- **Validation on CT outputs.** Generator outputs on CT, scored by more than one radiologist, with inter-reader agreement reported, and within-study as well as pooled correlation (§4).
- **Adversarial pairs.** Paraphrases that keep all facts and minimal edits that change one fact, in the style of CT-FineBench and ReEvalMed (§1, §3).

## 8. Summary

**In short.** Lexical and embedding metrics measure wording and can rank a wrong report above a correct one. Label metrics see findings but not side or size, and their averaging decides whether rare findings count. Accuracy over such labels says little when most labels are negative. CRG removes the advantage of empty and exhaustive reports and is, in effect, Youden’s index on pooled labels. Language-model judges see more, but the widely used ones were trained and validated on chest X-rays, and on CT their agreement with experts is low in the few studies that measured it. They can also be inflated by padding a report with normal sentences. Benchmarks for 3D CT VLMs mostly derive answers from report text, few test whether questions need the image, and several overlap the data that models are trained on. The defensible practice is to report several kinds of metric with their implementations, floors without the patient’s scan, per-finding results, and the exact test cohort.

The running example summarises the first half. On the five candidates, BLEU-4 and ROUGE-L put the wrong-side and denied-effusion reports first. Label F1 puts the wrong-side report level with the correct one. A GREEN-style judge ranks them as a radiologist would, unless it counts normal statements, in which case the padded report and the template gain (Figure 1). Each metric is blind to something, and the blind spots differ.

The second half rests on a few measurements. On CT-RATE, the scores of the four published report generators are close to CRG’s trivial floor (Figure 2). In CT-FineBench’s human study, the Kendall correlation of GREEN with experts is 0.063, and the best metric reaches 0.378. A report generator given another patient’s scan reaches a GREEN of 0.29 averaged over encoders, above one of the real models. A blind filter with eight rollouts passes 41% of items that the text answers correctly 60% of the time (Figure 4, our arithmetic).

## 9. Open problems

1.  **A ReXVal for chest CT.** No dataset in our sources gives several radiologists’ categorised error counts for generated chest CT reports with inter-reader agreement. CT-FineBench’s study has two experts and one model per dataset; AtomiMed’s has one reader and 20 abdominal CT cases. Without such a dataset, every claim that a metric “works on CT” rests on synthetic edits or teacher agreement.
2.  **Within-study agreement on CT.** RadEval’s pooled and blocked correlations differ for chest X-rays (§4). Whether the metrics used on CT-RATE can rank two models’ reports for the same scan has not been measured.
3.  **Laterality and size in metrics.** Label metrics cannot see side, and GREEN’s location category is not reported separately in CT papers. A metric that reports location, size, and severity errors per finding, validated on CT, would close the gap that candidate B exposes.
4.  **Judges that do not reward normal padding.** POLAR’s down-weighting of normal findings and RaTEScore’s type weights are two answers. Neither has been tested against naive normality on CT with expert ratings.
5.  **Provenance audit of CT benchmarks.** Which CT-RATE scans and reports appear in which derived benchmark (ReXGroundingCT, CT-FineBench, ActiveCTR-Bench), and in which split, has not been tabulated. Given that most CT VLMs train on CT-RATE, this table would show which benchmark results are clean.
6.  **Ground truth independent of the tool.** Benchmarks whose answers come from a segmenter should be checked against a second segmenter or manual masks on a sample, and agents evaluated with tools that do not share the ground truth’s segmenter.

## 10. Check yourself

1.  A candidate report has 40 words and the reference 50. What is BLEU’s brevity penalty? What would it be if the candidate had 60 words?
2.  Why does the wrong-side report B get label F1 1.00 in Figure 1, and which metric in the figure registers its error?
3.  RadFM’s pooled sensitivity is 0.052 and its false-positive rate 0.040. Compute its CRG with the simplified formula and compare with the published 0.335.
4.  Show from $\text{CRG} = 1/(3 - 2\,\text{TPR} + 2\,\text{FPR})$ that a report that says every finding is absent and a report that says every finding is present both score 1/3.
5.  Four reports have metric scores 0.9, 0.7, 0.5, and 0.3 and error counts 0, 2, 1, and 3. Compute Kendall’s τ between score and negated error count.
6.  A metric correlates at τ_b = 0.6 with error counts pooled over 50 studies, and at about 0 within studies. What does it measure, and can it choose between two models?
7.  GREEN’s paper reports 0.63 and 0.79 as correlations with radiologists on ReXVal. What does each number measure?
8.  A review reports BLEU-4 at τ = 0.462, GREEN at r = 0.79, and RaTEScore at r ≈ 0.82, and concludes that RaTEScore agrees best with radiologists. Give two reasons why this comparison does not hold.
9.  With ActiveCTR-Bench’s filter (8 rollouts, keep if at most 4 correct), what share of items survive that the text-only model answers correctly with probability 0.6? Which items does the filter not touch at all?
10. ActiveCTR-Bench’s agent scores 98.6% on measurement against 59.4% for GPT-5.4. Name two reasons why this does not show that the agent reads CT volumes better.
11. Which candidate in the running example imitates naive normality, and which design choice in POLAR is a defence against it?
12. In CheapCT, the shuffle floor averaged over encoders reaches GREEN 0.29, and BTB3DGridAvg scores 0.25 on real scans. What does this say about a paper that reports a GREEN of 0.30 for a new model without floors?
13. Using Greiner’s equality for jointly normal variables, what Kendall τ corresponds to a Pearson correlation of 0.79?

Answers

1.  $\text{BP} = e^{1 - 50/40} = e^{-0.25} = 0.78$. With 60 words, $c > r$, so BP = 1: longer candidates are not penalised (§1).
2.  The toy labeller, like CT-RATE’s, records whether a pleural effusion is present, not on which side. Only the GREEN-style score counts a location error, and drops to 0.83 (0.75 if matched normal statements are not counted, §2, §3).
3.  $1/(3 - 0.104 + 0.080) = 1/2.976 = 0.336$, the same as the exact computation from the published counts. The paper’s table gives 0.335, a difference in the third decimal (§2).
4.  All absent: TPR = FPR = 0, so $1/3$. All present: TPR = FPR = 1, so $1/(3 - 2 + 2) = 1/3$ (§2).
5.  Of six pairs, five are concordant (higher score with fewer errors) and one, (0.7, 2) against (0.5, 1), is discordant. $\tau = (5 - 1)/6 = 0.67$ (§Background).
6.  It tracks how hard a study is, not which report is better. It cannot choose between models, because model comparison is a within-study comparison (§4, Figure 3).
7.  0.63 is the Kendall correlation of the GREEN score with radiologists’ total error counts; 0.79 is the correlation of GREEN’s own unweighted count of errors with the radiologists’ counts (§4).
8.  τ and Pearson’s $r$ are on different scales (for jointly normal variables $r = 0.79$ corresponds to τ ≈ 0.58), and the values come from different papers and datasets. The 0.79 is GREEN’s error count, not its score. Also, τ = 0.462 is far from random ranking, which gives 0 (§Background, §4).
9.  About 41% (our arithmetic). Open-ended tasks are retained without filtering, and any item the filter model cannot answer blind but a stronger model can (§6).
10. Its measuring tool uses the same segmenter as the ground truth, so agreement is partly by construction, and the baselines received pre-rendered images, not the volume and the tool (§5).
11. Candidate E, which pads one finding with normal sentences. POLAR weights normal findings at 0.5 against 2 for abnormal ones (§3).
12. A score of 0.30 may be reachable with another patient’s scan. Without floors, the reader cannot tell how much of the score depends on the image (§6).
13. $\tau = (2/\pi)\arcsin 0.79 = 0.58$ (§Background).

## References

- 5C Network report 2026. From Slices to Reports: The State of AI in Cross-Sectional Medical Imaging. https://www.5cnetwork.com/research/from-slices-to-reports-2026.pdf
- Baharoon et al. 2025. ReXGroundingCT: A 3D Chest CT Dataset for Segmentation of Findings from Free-Text Reports. https://arxiv.org/abs/2507.22030
- Bai et al. 2024. M3D: Advancing 3D Medical Image Analysis with Multi-Modal Large Language Models. https://arxiv.org/abs/2404.00578
- Banerjee and Lavie 2005 (METEOR). METEOR: An Automatic Metric for MT Evaluation with Improved Correlation with Human Judgments. https://aclanthology.org/W05-0909/
- Barone et al. 2026. Brain3D: Brain Report Automation via Inflated Vision Transformers in 3D. https://arxiv.org/abs/2602.22098
- Buess et al. 2026 (POLAR). POLAR: Polarity-Aware and Anatomy-Conditioned Radiology Report Evaluation. https://aclanthology.org/2026.emnlp-main.2675.pdf
- Chaves et al. 2024. Towards a clinically accessible radiology foundation model: open-access and lightweight, with automated evaluation. https://arxiv.org/abs/2403.08002
- Chen et al. 2024a. BIMCV-R: A Landmark Dataset for 3D CT Text-Image Retrieval. https://arxiv.org/abs/2403.15992
- Chen et al. 2024e. Are We on the Right Way for Evaluating Large Vision-Language Models?. https://arxiv.org/abs/2403.20330
- Chen et al. 2026a. DeepTumorVQA: A Hierarchical 3D CT Benchmark for Stage-Wise Evaluation of Medical VLMs and Tool-Augmented Agents. https://arxiv.org/abs/2605.09679
- Delbrouck et al. 2022. Improving the Factual Correctness of Radiology Report Generation with Semantic Rewards. https://arxiv.org/abs/2210.12186
- Delbrouck et al. 2024 (RadGraph-XL). RadGraph-XL: A Large-Scale Expert-Annotated Dataset for Entity and Relation Extraction from Radiology Reports. https://aclanthology.org/2024.findings-acl.765.pdf
- Geirhos et al. 2020. Shortcut Learning in Deep Neural Networks. https://arxiv.org/abs/2004.07780
- Golchin and Surdeanu 2023. Time Travel in LLMs: Tracing Data Contamination in Large Language Models. https://arxiv.org/abs/2308.08493
- Hamamci et al. 2025b. CRG Score: A Distribution-Aware Clinical Metric for Radiology Report Generation. https://arxiv.org/abs/2505.17167
- Huang et al. 2024. FineRadScore: A Radiology Report Line-by-Line Evaluation Technique Generating Corrections with Severity Scores. https://arxiv.org/abs/2405.20613
- Kapoor and Narayanan 2022. Leakage and the Reproducibility Crisis in ML-based Science. https://arxiv.org/abs/2207.07048
- Kilicarslan 2026. The Value of the CT in the Scores: A Text-Only Baseline and a Multimodal LLM CT Reader on CT-SpatialVQA. https://arxiv.org/abs/2612.03972
- Kyung et al. 2025a. MedErr-CT: A Visual Question Answering Benchmark for Identifying and Correcting Errors in CT Reports. https://arxiv.org/abs/2506.19217
- Li et al. 2026b. Positive, Negative, or Unmentioned: Constrained 3D CT Report Generation via Masked Diffusion. https://arxiv.org/abs/2611.38834
- Liang et al. 2026b. When Do Cheap Probes Predict Expensive Training? Probing 3D-CT Encoders for Text Generation. https://arxiv.org/abs/2607.22771
- Lin 2004 (ROUGE). ROUGE: A Package for Automatic Evaluation of Summaries. https://aclanthology.org/W04-1013/
- Liu et al. 2019. Clinically Accurate Chest X-Ray Report Generation. https://arxiv.org/abs/1904.02633
- Lu et al. 2026. Beyond Scalar Scores: Exploring LLM-based Metrics for Clinical Significance Evaluation in Radiology Reports. https://arxiv.org/abs/2606.18797
- Maye-Lasserre et al. 2026. Generating Reports or Repeating Templates? Measuring and Mitigating Template Collapse in 3D CT Report Generation. https://arxiv.org/abs/2605.30984
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Ostmeier et al. 2024. GREEN: Generative Radiology Report Evaluation and Error Notation. https://arxiv.org/abs/2405.03595
- Papineni et al. 2002 (BLEU). Bleu: a Method for Automatic Evaluation of Machine Translation. https://aclanthology.org/P02-1040/
- Qian et al. 2026 (ACTOR). ACTOR: Agentic CT Reasoning with Radiologist-Aligned Actions. https://aclanthology.org/2026.emnlp-main.2402.pdf
- rajpurkarlab/ReXGroundingCT. rajpurkarlab/ReXGroundingCT. https://huggingface.co/datasets/rajpurkarlab/ReXGroundingCT/raw/main/README.md
- Sainz et al. 2023. NLP Evaluation in trouble: On the Need to Measure LLM Data Contamination for each Benchmark. https://arxiv.org/abs/2310.18018
- Suprijadi et al. 2026. Resolution Meets Reduction: Efficient Visual Context for 3D Radiology Report Generation. https://arxiv.org/abs/2608.08713
- Wang et al. 2026c. AtomiMed: Hierarchical Atomic Fact-Checking for Universal Clinical-Aware Medical Report Evaluation. https://arxiv.org/abs/2606.31292
- Wang et al. 2026d. Decoupling Perception from Generation for Agentic 3D CT Report Generation. https://arxiv.org/abs/2611.29167
- Wikipedia, BLEU. BLEU. https://en.wikipedia.org/wiki/BLEU
- Wikipedia, Kendall rank correlation coefficient. Kendall rank correlation coefficient. https://en.wikipedia.org/wiki/Kendall_rank_correlation_coefficient
- Xin et al. 2025. Med3DVLM: An Efficient Vision-Language Model for 3D Medical Image Analysis. https://arxiv.org/abs/2503.20047
- Xu et al. 2025a. RadEval: A framework for radiology text evaluation. https://arxiv.org/abs/2509.18030
- Yan et al. 2024. Worse than Random? An Embarrassingly Simple Probing Evaluation of Large Multimodal Models in Medical VQA. https://arxiv.org/abs/2405.20421
- Yu et al. 2023 (RadCliQ, Patterns). Evaluating progress in automatic chest X-ray radiology report generation. https://pmc.ncbi.nlm.nih.gov/articles/PMC10499844/
- Yuan et al. 2026a. CT-FineBench: A Diagnostic Fidelity Benchmark for Fine-Grained Evaluation of CT Report Generation. https://arxiv.org/abs/2604.24001
- Zhang et al. 2019. BERTScore: Evaluating Text Generation with BERT. https://arxiv.org/abs/1904.09675
- Zhang et al. 2024c. ReXrank: A Public Leaderboard for AI-Powered Radiology Report Generation. https://arxiv.org/abs/2411.15122
- Zhao et al. 2024. RaTEScore: A Metric for Radiology Report Generation. https://arxiv.org/abs/2406.16845
- Zheng et al. 2023b. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. https://arxiv.org/abs/2306.05685
