# Clinical failure modes on the language side of 3D CT VLMs, and their remedies

Source: https://xserban.github.io/folia/ct-vlm/posts/p3-3-failure-modes/ · version v0.5 (2026-12-03) · preview: not approved · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Han et al. 2024, §5, ¶3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 75 minutes at the default depth. Numbers marked “our derivation” are computed in the figure code from a stated model, not taken from a paper.*

## Introduction

**In short.** A 3D CT vision–language model (VLM) can see a finding and still not write it. Two 2026 studies measured this on the same public chest CT dataset. In one, report generators whose image encoders could classify findings well wrote reports that caught fewer than one in five of them and often repeated the same normal report for very different patients. In the other, the language model’s internal state still ranked scans by their findings almost as well as the image encoder did, and the loss appeared only at the moment the internal state was turned into words. This lecture names the errors that arise at that step (missed findings, invented findings, denied findings, findings on the wrong side, normal templates, unwarranted certainty), explains why the usual way of choosing words produces them, and goes through the remedies: changing how words are chosen, changing how the model is trained, and checking the report afterwards against independent evidence.

Phase 2 of this series was about the interface between a CT encoder and a language model: how many visual tokens it receives (P2.1), how their positions are encoded (P2.2), how they are organised by anatomy and how to test whether a sentence depends on them (P2.3), and what reading them costs (P2.4). Phase 3 is about the language model itself: which one to use and how it tokenises radiology text (P3.1), and what to fine-tune at which data scale (P3.2). This lecture is about what goes wrong when the language model writes the report, even when the visual evidence has reached it.

CLarGen’s authors give the clinical reason: a fluent report that omits a lung nodule or hallucinates a non-existent effusion is potentially harmful [Maye-Lasserre et al. 2026, §1, ¶1]. Their measurements and those of SelfCue’s authors point to the same place. On CT-RATE, classifiers on three encoders of increasing quality reach F1 0.385 to 0.512, while an end-to-end VLM built on the same encoders stays at 0.184–0.193 [Maye-Lasserre et al. 2026, §5.4, ¶2], and in SelfCue’s generators macro AUROC over the 18 abnormalities drops from 0.848 in the hidden states to 0.739 in the generated report [Liang et al. 2026d, abstract]. Both results place the loss after the encoder.

### The running example

We follow one chest CT from the CT-RATE validation split, read by a report generator of the most common design: a 3D encoder, a projector, a language model of 8 billion parameters fine-tuned with LoRA, and greedy decoding. Its reference report has four positive findings among CT-RATE’s 18 labels, close to the 3.43 abnormalities present per volume [Liang et al. 2026d, Table 7 (Appendix 3)] on that split (Liang et al. 2026d):

1.  a 6 mm nodule in the right lower lobe (label: lung nodule; prevalence 45.0% on the split SelfCue reports);
2.  coronary artery calcifications (coronary artery wall calcification; 24.8%);
3.  a small left pleural effusion (pleural effusion; 12.1%);
4.  a small pericardial effusion (pericardial effusion; 7.0%, the rarest of the 18).

The prevalences are from SelfCue’s per-abnormality table: pericardial effusion 7.0% [Liang et al. 2026d, Table 9 (Appendix 3)], pleural effusion 12.1% [Liang et al. 2026d, Table 9 (Appendix 3)], coronary artery wall calcification 24.8% [Liang et al. 2026d, Table 9 (Appendix 3)] and lung nodule 45.0% [Liang et al. 2026d, Table 9 (Appendix 3)]. The first three findings are P2.3’s running example, so its faithfulness tests apply unchanged. The fourth is new: it is the finding that the published report generators drop most often, and the sentence that denies it is part of the most common normal template on CT-RATE (§2).

### Scope of the lecture

The Background section covers how a language model chooses words, how it is trained, and how a generated report is turned into numbers. §1 defines five failure modes and the measurement that exposes each. §2 covers template collapse and the loss of rare findings; §3 the gap between what the hidden state holds and what the report says, with a threshold argument that explains most of both; §4 negation, laterality and location errors; §5 overconfidence. §6–§8 cover remedies in the order in which they act: at decoding time, at training time, and after generation by revision with independent evidence. §9 puts the published results side by side and says which comparisons they support. §10–§11 summarise and list open problems.

The lecture assumes P1.3 (AUROC, F1, report metrics and their protocol caveats) and P2.3 (hallucination, faithfulness, counterfactual tests). Quantities derived there are referred to, not derived again.

## Background: decoding, training and reading a report as labels

**In short.** A language model writes a report one word piece at a time. At each step it gives every possible next piece a score, turns the scores into probabilities, and a decoding rule picks one: usually the most probable. It was trained to make the reference reports probable, word by word. A finished report is graded by a second model that reads it and decides, for each of a fixed list of findings, whether the report says the finding is present. Anything the report does not mention counts as absent. These three facts (pick the most probable, train on the reference words, grade by a fixed list) explain most of what follows.

### Choosing the next token

An autoregressive language model, given the visual tokens and the text so far, outputs one score per entry of its vocabulary, a logit $z_v$. The softmax turns logits into probabilities,

$$
p(v) = \frac{\exp(z_v / T)}{\sum_{u} \exp(z_u / T)},
$$

where $T$ is the temperature. With four candidates whose logits are 2.0, 1.0, 0.5 and 0.2, the probabilities at $T = 1$ are 0.57, 0.21, 0.13 and 0.09; at $T = 0.5$ they sharpen to 0.82, 0.11, 0.04 and 0.02 (our arithmetic).

A decoding rule turns these probabilities into text. Greedy decoding takes the most probable token at every step. Beam search keeps the $b$ most probable partial sequences and returns the most probable complete one. Sampling draws a token at random from $p$, often after truncating the tail (top-$p$, or nucleus, sampling keeps the smallest set of tokens whose probabilities sum to $p$). The CT report generators in this lecture use all three: SelfCue’s decoders are greedy, CT-AGRG uses beam search with beam size 4 [Piazza et al. 2024, §5, ¶2], and CLarGen decodes at low temperature (0.2, top-p 0.9) [Maye-Lasserre et al. 2026, §4 (paragraph heading 2), ¶1].

Maximisation has a known side effect in open-ended text. Holtzman and colleagues found that maximization-based decoding such as beam search leads to text that is bland, incoherent or stuck in repetitive loops [Holtzman et al. 2019, abstract], and concluded that maximization is an inappropriate decoding objective for open-ended text generation [Holtzman et al. 2019, abstract]. In dialogue, sequence-to-sequence models tend to give safe, commonplace responses (e.g., “I don’t know”) regardless of the input [Li et al. 2015, abstract]. A radiology report is not open-ended text, but it has the same shape of risk: the safe, commonplace report is the normal one.

### The training objective

A report generator is trained by cross-entropy on the reference report with teacher forcing: at each position, the model sees the reference text up to that point and is penalised by $-\log p(\text{reference token})$. The loss of a report is the sum over its tokens. Two properties of this objective are relevant.

First, the loss is spread over every token, and most tokens of a chest CT report describe normal anatomy. SelfCue’s baseline writes reports of about 194 words [Liang et al. 2026d, Table 8 (Appendix 3)]; the sentence that carries a pericardial effusion is a handful of them. Dia-LLaMA’s authors make the same observation about the data: CT reports adhere to a rigid template with minor modifications for specific abnormalities, which hinders the model from capturing critical abnormal information [Chen et al. 2024b, §1, ¶1].

Second, cross-entropy is minimised by predicting the true conditional distribution of the next token. If, among training scans that look like this one, 20% of reports say “small pericardial effusion” at this point and 80% say “pericardial effusion-thickening was not observed”, a perfectly trained model gives the two continuations 0.2 and 0.8, and greedy decoding writes the second every time. Being right about the probability and being right about the sentence are different targets. §3 turns this into numbers.

### Reading a report as labels

Generated reports are graded by turning them back into labels. On CT-RATE this is done by a labeler built by the dataset’s authors: a RadBERT model fine-tuned on 800 annotated reports, which assigns each report 18 binary labels (Hamamci et al. 2024b). Two of its annotation rules decide what the label-based metrics can see. Conditions not referenced in the findings or the impression are considered absent; left and right mucoid impactions are grouped, and various lung opacities are grouped under lung opacity [Hamamci et al. 2024b, unnumbered section 4.2, ¶4]. So a report that omits a pericardial effusion and a report that denies it get the same label, and no label records a side.

Three numbers are then computed from the labels; P1.3 covers them in detail.

- *Clinical efficacy F1 (CE-F1).* F1 per abnormality, averaged over the 18 with equal weight (macro). SelfCue’s authors call it F1@0.5, macro over the 18 abnormalities at the fixed threshold of 0.5, and report beside it F1max, the best F1 over all thresholds and therefore an upper bound [Liang et al. 2026d, §5.1, ¶4]. The threshold here is on the labeler’s probability that the report states the finding.
- *AUROC of a report.* The labeler’s probability can also rank reports, and AUROC measures that ranking; it depends only on how the volumes are ranked and so is unchanged by any monotone transformation of the scores [Liang et al. 2026d, §3.1, ¶1]. The same holds for F1max, which is unchanged by a systematic shift in the scores [Liang et al. 2026d, §5.1, ¶4]. F1@0.5 is not.
- *GREEN.* A language-model judge (GREEN) compares the report with the reference sentence by sentence and counts errors in categories that include (a) false report of a finding, (b) missing a finding present in the reference, (c) misidentification of a finding’s anatomic location, (d) misassessment of severity [Ostmeier et al. 2024, Table 4 (§4)]. Unlike CE-F1, it counts every statement in the report, not only the 18 labels, and it sees location.

### Calibration and probes

A model is calibrated when its probabilities match frequencies: among statements made with probability 0.8, 80% are true. Guo and colleagues define the problem as predicting probability estimates representative of the true correctness likelihood, and found that modern neural networks are poorly calibrated [Guo et al. 2017, abstract], measured by the expected calibration error, the difference in expectation between confidence and accuracy [Guo et al. 2017, §2 (paragraph heading 2), ¶1].

A probe is a small classifier trained on frozen internal representations (visual embeddings, or the hidden states of the language model) to predict labels; the simplest is a linear probe, a linear classifier. A probe that reaches high AUROC shows that the information can be read from those states, and linearly so if the probe is linear. It does not show that the model uses it when it writes.

## 1. Five failure modes

**In short.** A generated report can go wrong on the language side in five ways, and a sixth problem cuts across them. It can leave out a finding the scan shows (omission). It can state a finding the scan does not show (hallucination). It can state the opposite of the truth, for example by denying a finding that is present (negation error), or put a finding on the wrong side or in the wrong lobe (laterality or location error). It can write nearly the same normal report for many different patients (template collapse). Across all of these, it can state its content with more certainty than the evidence supports (overconfidence). Each is exposed by a different measurement, and the most common metric, label F1 on CT-RATE, sees only some of them.

### Definitions on the running example

For the running example, the five failures, and overconfidence as a property of how any of them is stated, look as follows.

*Omission.* The report says nothing about the pericardium. Under the CT-RATE labeler, the pericardial effusion is then absent: a false negative.

*Hallucinated finding.* The report adds “mild bronchiectasis”, which the scan does not show: a false positive. The term comes from captioning, where models hallucinate objects not in the scene, and standard metrics, which measure similarity to reference captions, may not capture this [Rohrbach et al. 2018, abstract]; in large VLMs, objects that appear frequently or co-occur with those in the image are prone to be hallucinated [Li et al. 2023b, abstract]. P2.3 covers the general background. In CT, Med3DVLM’s authors report that their model generates incorrect findings such as hepatic steatosis, contrast enhancement and iliac arteriovenous malformation, suggesting a tendency to overgeneralize common radiological patterns [Xin et al. 2025, §4.2.2, ¶2].

*Negation error.* The report says “Pericardial effusion-thickening was not observed.” This is worse than omission for a reader, because it asserts normality, but the CT-RATE labeler scores it the same way: conditions not referenced in either section are considered absent [Hamamci et al. 2024b, unnumbered section 4.2, ¶4], and a negated finding is absent too. The labeler has to recognise negation for the second case to come out right, which is why radiology labelers were built to detect it (§4).

*Laterality or location error.* The report says “small right pleural effusion” for the left-sided effusion, or “nodule in the right middle lobe” for the right lower lobe. The label (pleural effusion, lung nodule) is correct, so CE-F1 counts a true positive. GREEN has a category for it: misidentification of a finding’s anatomic location [Ostmeier et al. 2024, Table 4 (§4)].

*Template collapse.* The report is the same normal report the model writes for a quarter of all scans, perhaps with one sentence changed. The term is CLarGen’s: the tendency of autoregressive VLMs to produce fluent but repetitive reports that omit patient-specific findings [Maye-Lasserre et al. 2026, §3, ¶1]. It is a property of the set of reports, not of one report, and shows up as omissions and negation errors in each.

*Overconfidence.* Any of the above, stated flatly. A report that writes “no pericardial effusion” carries no signal that the model’s internal probability for an effusion was 0.3 rather than 0.01. §5 asks whether CT papers measure this; mostly they do not.

### Measurements that expose each failure

| Failure | Running-example sentence | Visible to CT-RATE label F1? | Measurements that expose it |
|----|----|----|----|
| Omission | (nothing about the pericardium) | yes, as a false negative | recall per finding; prevalence-stratified recall (§2); GREEN “missing finding” |
| Hallucinated finding | “mild bronchiectasis” | yes, as a false positive, if among the 18 labels | precision; GREEN “false report of a finding”; P2.3’s counterfactual tests |
| Negation error | “pericardial effusion-thickening was not observed” | only as a false negative, the same as omission | sentence-level negation detection (NegBio-style); GREEN, which reads the sentence |
| Laterality or location error | “small right pleural effusion” | no: the labels have no side | GREEN “location”; laterality and lobe question sets (DCP-PD, §4); laterality swaps (P2.3) |
| Template collapse | the dominant normal report | indirectly, through low recall | effective vocabulary, normal-bias similarity, share of the most frequent report (§2) |
| Overconfidence | any of the above, stated without hedging | no | calibration of the model’s probabilities; hedging behaviour; selective prediction (§5) |

The table explains why the remedies in §6–§8 are judged mainly by CE-F1 and GREEN: these are the two numbers every recent CT-RATE paper reports. CE-F1 sees omissions and hallucinations among 18 findings. GREEN sees more, including location, but it is a reference-based judge and, as SelfCue’s authors put it, counts about ten findings per report against the 3.43 of the 18 abnormalities present [Liang et al. 2026d, §5.2, ¶4], so a large change in the 18 can be a small change in GREEN.

#### The common cause (research level)

The five failures are not independent. Omission, negation errors and template collapse are three views of one behaviour: the model writes the normal sentence when the abnormal one would have been right. Hallucination is the reverse error and becomes the main risk once a remedy pushes the model toward abnormal sentences (§6, §8). Laterality errors are a separate mechanism (the information about side may never have reached the language model, P2.3 §1), and overconfidence is a property of how any of these is stated. The next two sections explain the first group, which is the largest.

## 2. Template collapse and rare findings

**In short.** On CT-RATE, the published end-to-end report generators write reports that look right and score well on word-overlap metrics, yet mention fewer than one in five of the findings present. Their outputs are much less varied than real reports: one model writes the same normal report for 29% of scans. Rare findings almost never survive; one finding present in 112 scans was mentioned by two models in none of them. A better image encoder does not help these models, although it helps a classifier built on the same encoder. The authors of these measurements call the behaviour template collapse.

### Fluent reports with low clinical F1

CLarGen’s authors compared four public report generators on CT-RATE’s validation split with four kinds of measurement: overlap with the reference text, label F1, diversity of the outputs, and recall by prevalence (Maye-Lasserre et al. 2026). Their summary is that all VLM baselines achieve high NLP scores and radiology formalism, while their macro-F1 stays below 0.20 [Maye-Lasserre et al. 2026, §5.1, ¶1]. CT-CHAT, for example, has ROUGE-L 0.382 and METEOR 0.399 with macro F1 0.189, precision 0.493 and recall 0.164 [Maye-Lasserre et al. 2026, Table 1 (§5)]. The authors interpret the combination: low recall with comparatively higher precision suggests a bias toward predicting normal findings while failing to report present abnormalities [Maye-Lasserre et al. 2026, §5.1, ¶1].

On CT-RATE, word-overlap metrics are negatively related to label F1: across the models, all four correlations between overlap metrics and macro F1 are negative [Maye-Lasserre et al. 2026, Appendix 1.5.2, ¶1], METEOR’s most strongly (Pearson −0.914 [Maye-Lasserre et al. 2026, Table 2 (Appendix 1)]). A normal report is a good textual match for most CT-RATE references, because most reference sentences describe normal anatomy. In the same paper, an LLM judge found that baselines score highly on radiology style but drop sharply on factual accuracy, medical coherence and clinical safety [Maye-Lasserre et al. 2026, §5.3, ¶1].

### Diversity and the dominant template

The authors measure diversity with distinct-$n$ (the share of distinct $n$-grams) and with an effective vocabulary, $\text{effV}_n = 2^{H_n}$, where $H_n$ is the entropy in bits of the corpus-level $n$-gram distribution. A corpus that uses 300 phrases equally often has $\text{effV} = 300$; one that uses 3,000 phrases but repeats 300 of them most of the time has an effV not far above 300. As the authors put it, unlike distinct-n, it is frequency-weighted, so a corpus dominated by a handful of templates has a small effV even if its raw count of unique n-grams is large [Maye-Lasserre et al. 2026, §4 (paragraph heading 3), ¶4].

In bigrams, VLM baselines occupy 271–1393 effective bigrams against 2402 for the ground-truth reports [Maye-Lasserre et al. 2026, §5.1, ¶1], while CLarGen reaches 76% of the ground-truth effective bigram repertoire [Maye-Lasserre et al. 2026, §5.1, ¶1]. A second measure, normal-bias similarity (NBS), is the cosine similarity between each generated report and an embedding of normal reference reports [Maye-Lasserre et al. 2026, §4 (paragraph heading 3), ¶4], averaged over the test set; CT-CHAT’s is 0.877 and CLarGen’s 0.730 (Table 1).

Counting repeated reports shows the same at the level of cases. On the 1,564-scan subset, the ground truth’s most common report appears 13 times (0.8%); CT-CHAT emits its most frequent template 452 times (28.9%) and SAMF 325 times (20.8%) [Maye-Lasserre et al. 2026, Appendix 1.5.1, ¶1], and both templates describe an entirely normal chest [Maye-Lasserre et al. 2026, Appendix 1.5.1, ¶1]. The fourth sentence of CT-CHAT’s template denies the running example’s rarest finding: “Findings: Trachea, both main bronchi are open. Mediastinal main vascular structures, heart contour, size are normal. Thoracic aorta diameter is normal. Pericardial effusion-thickening was not observed.” [Maye-Lasserre et al. 2026, Table 1 (Appendix 1)]. For the running example, a model that writes this template makes a negation error about the pericardial effusion; the paper prints only the start of the template, and the rest of this entirely normal report either denies or omits the other three findings.

### Rare findings

The authors split the 18 findings into quartiles by prevalence and report mean recall on the rarest quartile (Surv_rare) and the most common (Surv_common). Across all VLM baselines, recall on the rare quartile is between 0.000 (SAMF) and 0.088 (Reg2RG), while recall on the common quartile is 0.19–0.30, a gap of 0.11 to 0.24 [Maye-Lasserre et al. 2026, §5.2, ¶1]. They describe it as a conservative failure mode, where the models maintain accuracy by generating generic normal templates and avoiding the risk of reporting abnormalities [Maye-Lasserre et al. 2026, §5.2, ¶1].

Per finding, the running example’s pericardial effusion shows the loss most clearly. It is present in 112 scans of the subset; CT-CHAT mentions it in 0.009 of them, Reg2RG and SAMF in none, CLarGen in 0.714 [Maye-Lasserre et al. 2026, Table 4 (Appendix 1)]; the authors note that neither SAMF nor Reg2RG mentions pericardial effusion in a single case across the entire test set [Maye-Lasserre et al. 2026, Appendix 1.5.3, ¶1].

Two earlier CT papers had named the same cause. Dia-LLaMA’s authors wrote that the imbalance of normal and abnormal cases may bias models toward normal samples, and frequent template sentences may overwhelm the critical abnormal information [Chen et al. 2024b, abstract]; CT-AGRG’s authors that an end-to-end approach may lead to incomplete reports [Piazza et al. 2024, §1, ¶1]. CLarGen’s authors measured it.

### Encoder quality

If omission came from weak visual features, a stronger encoder would reduce it. CLarGen’s authors tested this with three encoders under three read-outs: a linear classifier on the frozen embedding, an end-to-end LLaVA-style VLM, and their own decoupled pipeline (§7). The classifier rises from F1 0.385 to 0.512 with encoder quality; the end-to-end VLM stays nearly flat (0.184–0.193); CLarGen rises from 0.342 to 0.486 [Maye-Lasserre et al. 2026, §5.4, ¶2].

| Encoder | Classifier only | End-to-end VLM | CLarGen |
|---------|-----------------|----------------|---------|
| CT-CLIP | 0.385           | 0.189          | 0.342   |
| Curia   | 0.464           | 0.184          | 0.431   |
| HLIP    | 0.512           | 0.193          | 0.486   |

These are the paper’s Table 2 values [Maye-Lasserre et al. 2026, Table 2 (§5)], macro F1 on CT-RATE. The end-to-end VLM loses between 0.196 and 0.319 F1 against the classifier on the same encoder, and the loss grows with encoder quality (our arithmetic). The authors’ reading is that the generation objective itself becomes the bottleneck [Maye-Lasserre et al. 2026, §5.4, ¶2].

A further ablation feeds HLIP’s features directly to two current VLM backbones and fine-tunes them. These generate only 1.51 and 1.97 positive findings per report against 3.43 per volume in the ground truth, with macro F1 0.240 and 0.316 against 0.497 for CLarGen [Maye-Lasserre et al. 2026, Appendix 1.6, ¶2] (0.497 in this appendix experiment; CLarGen’s tables report several settings between 0.486 and 0.497), and drop 59.6–69.3% of the true positives of CLarGen’s own detector [Maye-Lasserre et al. 2026, Appendix 1.6, ¶2]. The authors conclude that visual input alone does not prevent template collapse; autoregressive decoders still suppress weak clinical evidence unless the pipeline makes clinical content explicit before generation [Maye-Lasserre et al. 2026, Appendix 1.6, ¶2].

#### Scope of the evidence (research level)

All of CLarGen’s measurements are on CT-RATE, and broader validation across institutions, anatomies and imaging modalities is left for future work [Maye-Lasserre et al. 2026, unnumbered section 1, ¶1]. CT-RATE’s reports come from one institution and follow a house template, which may make collapse onto a template easier than on more varied reports. The baselines are public checkpoints run by the authors; their training data and decoding settings differ. The authors attribute the collapse to extreme class imbalance and noisy 3D signals, under which next-token prediction incentivises the model to ignore weak visual evidence [Maye-Lasserre et al. 2026, §5.1, ¶1]; they label it a hypothesis. §3 gives a quantitative version of it that the reader can check.

## 3. The gap between hidden state and report

**In short.** SelfCue’s authors fitted a simple classifier to the language model’s internal state while it was writing and found that the state ranks scans by each finding about as well as the image encoder does. The written report ranks them clearly worse. So the information is lost when the state is turned into words, not before. A short calculation shows why this loss is expected. If the model states a finding only when it is more likely than not, then a finding present in 7% of scans needs very strong evidence before it is written, and most cases fall short even when the model ranks them well. Common findings are barely affected. That is the pattern §2 measured.

### Information in the hidden state

SelfCue’s authors fitted a probe to the hidden states of a LLaVA-style report generator (encoder COLIPRI, language model Llama-3.1-8B) to predict the 18 CT-RATE labels; it is the CheapCT probe head, which also scores the visual tokens the encoder hands to the projector [Liang et al. 2026d, §3.1, ¶1]. They compared its macro AUROC with that of the generated report, scored through the RadBERT labeler (Liang et al. 2026d). The language model holds the information at every layer probed, 0.839 to 0.848; the report then scores 0.739; that surfacing gap of 0.109 opens when the hidden state becomes tokens [Liang et al. 2026d, §3.2, ¶1]. The gap does not depend on the component: with a different encoder (VISD+CT-CLIP) it is 0.100, and with a different language model (MedGemma-27B) 0.112 [Liang et al. 2026d, §3.2, ¶1].

The comparison is fair in one respect and not in another. AUROC is invariant to monotone transformations of the score, so the hidden state is not favoured by being continuous while the report is passed through a labeler. But the report is close to a yes-or-no statement per finding, and a yes-or-no score can rank only two groups. The probe’s AUROC is an upper bound on what any report that states findings as present or absent could reach. The next subsection shows how much of the gap that alone accounts for.

### The threshold argument

Consider one finding with prevalence $\pi$, and suppose the model’s internal evidence for it is a score $s$ with $s \sim \mathcal{N}(0, 1)$ on scans without the finding and $s \sim \mathcal{N}(d', 1)$ on scans with it. This binormal model has $\text{AUROC} = \Phi(d'/\sqrt{2})$, where $\Phi$ is the standard normal distribution function, so AUROC 0.85 corresponds to $d' = 1.47$. A model trained by cross-entropy that is well calibrated gives the posterior probability

$$
P(\text{present} \mid s) = \frac{\pi\, e^{d' s - d'^2/2}}{\pi\, e^{d' s - d'^2/2} + (1 - \pi)}.
$$

Greedy decoding writes the more probable of “effusion” and “no effusion”, so it states the finding when this posterior exceeds 0.5. Solving for $s$ gives the threshold

$$
t^\ast = \frac{d'}{2} + \frac{1}{d'} \ln \frac{1 - \pi}{\pi}.
$$

The first term is the midpoint between the two score distributions. The second grows as the finding gets rarer and shrinks as the ranking improves. For the running example’s pericardial effusion ($\pi = 0.07$) at AUROC 0.85, $t^\ast = 0.73 + 1.77 = 2.50$, and the share of effusions with a score above it, the recall, is $1 - \Phi(2.50 - 1.47) = 0.15$. For the lung nodule ($\pi = 0.45$), $t^\ast = 0.87$ and recall is 0.72. Same ranking quality, five times the recall (our derivation; the figure code computes all of these).

**Figure 1.** **How prevalence decides whether a well-ranked finding is written.** The two curves are the model’s internal score for scans without the finding (slate) and with it (teal), each scaled by how many scans of that kind there are; the dashed line is the score above which the report states the finding, and the shaded areas are what gets stated. With the presets at AUROC 0.85, the pericardial effusion (prevalence 7.0%) is stated in 15% of the scans that have it under the more-likely-than-not rule (F1 0.24), the lung nodule (45.0%) in 72%. Re-weighting to 50:50 raises the effusion’s recall to 77% at precision 20%; the best threshold for F1 gives 0.41. Averaged over the four findings, F1 is 0.49 under the rule and 0.57 at the best per-finding threshold. Our derivation from a binormal model with equal variances and a calibrated posterior; prevalences from SelfCue’s Table 9.

Figure 1 shows three consequences.

1.  *Omission is selective by prevalence.* Under the more-likely-than-not rule, recall falls from 0.72 to 0.49, 0.27 and 0.15 across the four findings (nodule, coronary calcification, pleural effusion, pericardial effusion) at a fixed AUROC of 0.85, while precision stays between about 0.65 and 0.76. That is CLarGen’s pattern of low recall, comparatively high precision, and near-zero survival of rare findings (§2), produced here by a model that ranks every finding equally well.
2.  *The report ranks worse than the state that wrote it.* If a report states a finding or not, its AUROC equals the mean of recall and specificity. Under the rule above, this is 0.77 for the nodule and 0.57 for the pericardial effusion, a macro of 0.67 over the four findings, from a state whose AUROC is 0.85 for each (our derivation). Binarising at the prevalence-dependent threshold alone produces a gap of the size SelfCue reports. Real reports hedge and the labeler outputs a probability, so the measured gap can be smaller than this.
3.  *The fix is a threshold, not more information.* Lowering the threshold for rare findings recovers recall at a cost in precision. Prevalence re-weighting, where training counts each class as if it were half the data, puts the threshold at the midpoint $d'/2$ for every finding and yields the same recall, 0.77, everywhere; the effusion’s precision falls to 0.20. The best F1 lies between the two.

The argument does not depend on the Gaussian shape. Any score whose class-conditional distributions overlap gives a posterior that needs a likelihood ratio of $(1 - \pi)/\pi$ to reach 0.5: 13.3 for the pericardial effusion and 1.2 for the nodule. Rarer findings need stronger evidence to be written.

### Predictions of the threshold argument

Three predictions follow, and SelfCue’s measurements allow each to be checked.

*Remedies that move the threshold gain mostly on rare findings.* SelfCue’s gain in F1max over its baseline concentrates on the rarest group, 0.105 against 0.039 and 0.037 for the other groups, and the rank correlation between prevalence and gain runs from −0.51 to −0.65 across the three model pairs [Liang et al. 2026d, Appendix 3.3, ¶3]. For pericardial effusion, the gain in F1max is +0.151; for the lung nodule it is −0.002 [Liang et al. 2026d, Table 9 (Appendix 3)].

*Scores that re-choose the cut change less than F1@0.5.* Two thresholds are involved in scoring a report: the generator’s implicit threshold $t^\ast$ for writing a finding, and the cut on the labeler’s probability that turns the written report into labels. F1@0.5 and F1max differ only in the second [Liang et al. 2026d, Appendix 2.2, ¶1], and F1max gains its extra 0.03 to 0.05 at cuts that differ between abnormalities and mostly sit far below 0.5 [Liang et al. 2026d, Appendix 2.2, ¶1]. Because real reports hedge and the labeler’s probabilities are graded, a per-finding cut can absorb part of a change in how often a checkpoint writes a finding; a fixed cut cannot. SelfCue’s authors found that across checkpoints of the baseline, F1@0.5 varies three to four times as much as F1max, with a standard deviation of 0.037 against 0.011 [Liang et al. 2026d, Appendix 3.2, ¶1]. F1@0.5 measures ranking and the writing threshold together; part of a reported F1@0.5 gain can be a change of threshold.

*A pure threshold shift costs precision.* Under the model, lowering the thresholds at fixed ranking means more findings are written and precision falls: summed over the four findings at AUROC 0.85, the expected number written per scan rises from 0.67 under the more-likely-than-not rule to 1.40 with re-weighting (our derivation). The decoding step of SelfCue looks like this: from $M_{\mathrm{cond}}$ to SelfCue, mentions per volume rise from 2.01 to 2.40 and precision falls slightly, 0.590 to 0.577 [Liang et al. 2026d, Table 7 (Appendix 3)]. Against the baseline the picture differs: SelfCue’s gain over $M_{\mathrm{base}}$ is mostly recall, 0.338 to 0.452, and it mentions no more abnormalities per volume than the baseline does, so it wins recall by mentioning different abnormalities rather than more of them [Liang et al. 2026d, Appendix 3.3, ¶1], with precision up from the baseline’s 0.509 [Liang et al. 2026d, Table 7 (Appendix 3)] to 0.577. Precision and recall rising together at an unchanged number of mentions cannot come from moving a threshold at fixed ranking, which trades one against the other; $M_{\mathrm{cond}}$ already raises precision to 0.590 while writing fewer findings (2.01). The condition and the contrast also change which scans get which finding. The rise in report AUROC (0.739 to 0.775, §6) is consistent with this but does not show it by itself, since lowering the writing threshold alone also raises a binarised report’s AUROC: in the model of Figure 1, moving every threshold to the midpoint raises the macro value over the four findings from 0.67 to 0.77 at a fixed hidden-state AUROC of 0.85 (our derivation).

#### Limits of the argument (research level)

The argument treats the report as one independent yes-or-no decision per finding made from a calibrated posterior. Real generation differs in three ways. First, the decision is spread over tokens: once a report has started the sentence “Pericardial effusion-thickening was not”, the negation is settled by the language that preceded it, not by a fresh look at the evidence. Second, the model is not necessarily calibrated. If it is overconfident toward the normal sentence, the effective threshold is higher than $t^\ast$; if it was trained with a reweighted loss, lower. Third, findings are correlated (effusions co-occur), so the decisions are not independent. None of these removes the main effect, which comes from the prior odds $(1 - \pi)/\pi$ in any calibrated posterior.

The argument also says what it does not explain. It accounts for omission and its prevalence profile, but not for hallucination of findings the scan lacks, for laterality errors (§4) or for repetition of the same template sentence by sentence. The last has an additional cause: once the model is on a normal template, each next normal sentence is likely given the text so far, which is the degeneration Holtzman and colleagues describe for maximisation-based decoding (Holtzman et al. 2019).

#### Related observations outside CT (research level)

Burns and colleagues proposed reading what a language model knows from its activations without supervision, finding a direction in activation space that satisfies logical consistency, such as a statement and its negation having opposite truth values [Burns et al. 2022, abstract], and framed the goal as discovering what language models know, distinct from what they say [Burns et al. 2022, abstract]. Kadavath and colleagues found that larger models are well calibrated on multiple-choice and true/false questions provided in the right format [Kadavath et al. 2022, abstract]. SelfCue’s surfacing gap is a CT instance of the knowing-versus-saying distinction, measured with labels rather than without them.

## 4. Negation, laterality and location errors

**In short.** A report can name the right finding and still be wrong about it: it can deny it, put it on the wrong side, or put it in the wrong lobe. Radiology report labelers were built to detect negation, because most findings in a report are stated as absent. But the labels used to score CT-RATE reports keep only present or absent per finding, with no side, so the main CT metric cannot separate denying a finding from omitting it and cannot see the side at all. The one CT study in our set that measures side and lobe directly finds that these questions remain hard even for models that score well on the usual metric.

### Negation in reports and in labelers

A chest CT report states many findings as absent: CT-CHAT’s normal template (§2) is a list of them. Peng and colleagues, who built the NegBio labeler, put it this way: negative and uncertain medical findings are frequent in radiology reports, but discriminating them from positive findings remains challenging for information extraction [Peng et al. 2017, ¶3 of the extracted text]. They call a finding negative if it is negated, and uncertain if in an equivocal or hypothetical statement [Peng et al. 2017, unnumbered section 1, ¶1], and their labeler uses patterns on universal dependencies to identify the scope of negation and uncertainty triggers [Peng et al. 2017, ¶3 of the extracted text]. CheXpert’s labeler similarly captures uncertainties present in the reports by using an uncertainty label [Irvin et al. 2019, unnumbered section 1, ¶2]: present, absent, uncertain or not mentioned.

The CT-RATE labels collapse these states to two. Conditions not referenced in either section are considered absent [Hamamci et al. 2024b, unnumbered section 4.2, ¶4], and a denied condition is absent too. Dia-LLaMA’s evaluation made the same choice on another CT dataset: due to the clinical focus on present diagnosis, all other states were categorized as absent [Chen et al. 2024b, §3.1, ¶1]. For the running example, three reports get the same label for the pericardial effusion: one that omits it, one that writes “Pericardial effusion-thickening was not observed”, and one that writes “small pericardial effusion cannot be excluded” if the labeler reads the hedge as absent. Only the second is a negation error in the sense of a false statement, and only the third carries the uncertainty a reader needs.

This has a consequence for the remedies. A method that raises CE-F1 by converting denials into statements of presence and a method that converts omissions into statements of presence look the same in CE-F1. Whether a report generator is making negation errors, as opposed to omissions, is measurable only at the sentence level. GREEN’s error categories (false report of a finding, missing finding, location, severity [Ostmeier et al. 2024, Table 4 (§4)]) come closest (Ostmeier et al. 2024), but none of the CT papers in this lecture reports negation errors separately from omissions. §11 lists this as an open problem.

### Laterality and location

Laterality is invisible to the CT-RATE labels: left and right mucoid impactions are grouped under mucoid impaction, and various lung opacities under lung opacity [Hamamci et al. 2024b, unnumbered section 4.2, ¶4], and no label carries a side. The running example’s report could swap the side of the pleural effusion and the lobe of the nodule without changing its CE-F1.

P2.3 traced part of the cause to the encoder: in ORGANIC-3D’s measurements, public encoders reach at most 66% laterality accuracy [Liu et al. 2026b, §1, ¶4], so the side may never reach the language model. The language side adds its own risk. If one side is more frequent for a finding in the training reports, a model with weak evidence for the side writes the more frequent word, which is the threshold argument of §3 applied to a two-valued attribute. None of the papers in our set measures this side bias for CT reports.

The authors of DCP-PD (discriminative cue prompting with prompt dropout, §7) built the one direct test in our set: a hierarchical, location-aware question-set protocol (presence → laterality → lobe) to assess pathology-location grounding, showing that fine-grained spatial localisation remains challenging even for models that score highly on current benchmarks [Wang et al. 2026a, abstract]. QAS1 probes presence or absence, QAS2 laterality, and QAS3 the lung lobe [Wang et al. 2026a, §3.3, ¶1]. On these questions, DCP-PD’s authors report results on the two location question sets, laterality and lobe: DCP-PD improves F1 over the base VLM across both question sets and in most cases approaches the standalone classifier [Wang et al. 2026a, §4.2, ¶5], with one exception, consolidation in the right middle lobe, where the classifier was weaker than the base VLM [Wang et al. 2026a, §4.2, ¶5]. The exception suggests that when the cue is weak on location, the report tends to follow it (§7).

### Measuring these errors

| Error | Running-example instance | What detects it | CT evidence in this lecture |
|----|----|----|----|
| Negation | “Pericardial effusion-thickening was not observed.” | sentence-level negation scope (NegBio); GREEN; a four-state label (CheXpert) | none reported separately |
| Hedge read as absent | “cannot be excluded” | uncertainty label (CheXpert); hedging analysis (§5) | none reported separately |
| Laterality | “right pleural effusion” | GREEN location category; laterality questions (QAS2); laterality swaps (P2.3) | DCP-PD QAS2; ORGANIC-3D encoder accuracy |
| Lobe | “right middle lobe nodule” | lobe questions (QAS3); GREEN location | DCP-PD QAS3 |

#### A worked case of label masking (research level)

Consider a worked case. Suppose a remedy changes the running example’s report from CT-CHAT’s template to a report that states all four findings but puts the pleural effusion on the right. CE-F1 for this scan rises from 0 of 4 positives to 4 of 4. GREEN, which has no category for a denial as such, counts three resolved missing findings and the pericardial effusion as a fourth (or, if its judge treats the explicit denial as a false statement, as a resolved false report), plus one new location error. A reader is told about a left-sided effusion on the wrong side, which may lead to an ultrasound on the wrong side. The label metric records a perfect scan; the clinical outcome is mixed. For this reason §8’s revision study reports GREEN and its categories beside CE-F1, and the DCP-PD question sets carry more weight than their size suggests.

## 5. Overconfidence

**In short.** A report states findings flatly. It does not say that the model was 30% sure of an effusion before writing “no effusion”. General work on language models shows that their probabilities can be calibrated, that they can learn to state their uncertainty in words, and that uncertainty over the meaning of answers is a better signal than uncertainty over the exact words. None of the CT report generators in this lecture measures calibration or hedging. Two CT papers raise the concern in passing: one avoids a training step known to harm calibration, the other expects a larger model to hallucinate with more confidence.

### Loss of certainty in the report

A report generator has a probability for every token, and through the threshold argument of §3, an implicit probability for every finding. The report discards both. “Pericardial effusion-thickening was not observed” reads the same whether the model’s posterior for an effusion was 0.01 or 0.45. A reader who knows that the generator under-reports rare findings cannot tell which denials to trust.

There are three places to recover certainty. The model’s token probabilities can be calibrated, so that a 0.3 means 30%. The model can be trained to say how sure it is in the report text. Or the uncertainty can be estimated from outside, by sampling several reports and measuring how much they disagree.

### Calibration of probabilities

Guo and colleagues found that modern neural networks, unlike those from a decade ago, are poorly calibrated [Guo et al. 2017, abstract], and that temperature scaling, a single-parameter variant of Platt scaling, is surprisingly effective at calibrating predictions [Guo et al. 2017, abstract]. For language models, Kadavath and colleagues found larger models well calibrated on multiple-choice and true/false questions provided in the right format [Kadavath et al. 2022, abstract], and trained models to predict whether they know the answer, P(IK), which they predict well and partially generalise across tasks, though calibration of P(IK) on new tasks is a struggle [Kadavath et al. 2022, abstract].

Fine-tuning steps after supervised training can undo calibration. The Generative-InfoNCE study of CT and MRI report generation stops after supervised instruction tuning and does not apply preference optimization, which can impair LLM calibration [Shukla et al. 2026 (MLMI), ¶18 of the extracted text]. P3.2 covers preference optimisation. A step meant to improve reports can thus make their implicit probabilities less trustworthy.

### Uncertainty in words and in meaning

Lin and colleagues showed that a GPT-3 model can learn to express uncertainty about its own answers in natural language, without use of model logits [Lin et al. 2022, abstract]. For reports, this would mean hedged statements whose hedges are calibrated: “possible small pericardial effusion” should be right about as often as the model’s internal probability says.

Kuhn and colleagues pointed out a difficulty with measuring uncertainty from samples: different sentences can mean the same thing, so they introduce semantic entropy, an entropy that incorporates linguistic invariances created by shared meanings [Kuhn et al. 2023, abstract]. A CT report sampled ten times will differ in wording every time; what matters is whether the samples agree on the 18 findings and their sides. Mapping each sampled report to its labels, then computing the entropy of the label vector per finding, is the CT version of semantic entropy. For the 18 presence labels, the labeler of the Background section already supplies the mapping; the sides would need a location-aware extractor, such as the question sets of §4.

### Evidence in CT

None of the CT papers in our set reports calibration error, verbalised uncertainty, or sample-based uncertainty for generated reports. The concern appears in two places. AdaRAG-CT’s authors expect a 70B generator, with stronger language priors, to produce more confident hallucinations from the same visual input, which case-relevant evidence counters [Liang et al. 2026a, §6, ¶2], stated as an expectation, not a measurement. CLarGen’s most frequent output covers only 28 cases (1.8%) [Maye-Lasserre et al. 2026, Appendix 1.5.1, ¶2], and this template explicitly acknowledges diagnostic uncertainty due to the non-contrast examination rather than asserting normality [Maye-Lasserre et al. 2026, Appendix 1.5.1, ¶2]. That is an observation about one template, not a hedging rate over the corpus.

CLarGen’s authors name the clinical risk directly: automation bias, where fluent outputs may cause radiologists to under-scrutinize missed rare findings [Maye-Lasserre et al. 2026, unnumbered section 1, ¶1]. Overconfidence is what turns an omission into that risk.

#### A proposed calibration measurement (research level)

The threshold argument suggests a direct test. Take the per-finding posterior $p$ from a probe on the hidden state (SelfCue’s readout, §6), bin the scans by it, and compute two curves per bin: how often the finding is present (the probe’s reliability diagram, which lies on the diagonal if the probe is calibrated) and how often the report states it (the statement-rate curve). A calibrated model decoded greedily, as in §3, gives a statement-rate curve that is a step at $p = 0.5$: never below, always above. That step already suppresses rare findings, whose $p$ seldom exceeds 0.5. Template collapse shows as a step shifted well above 0.5, or a curve that stays near zero. A report that conveys its uncertainty would instead hedge in the bins between, using graded hedges (“cannot be excluded”, “possible”, “probable”) whose expressed confidence rises with $p$, so that among scans given each hedge the finding is present at the rate the wording implies; a report tuned to a clinical operating point would move the step to a chosen $p = \tau_c$. The two curves side by side would show calibration and the surfacing gap in one figure. We have not found this measurement in the CT literature.

## 6. Decoding-time remedies

**In short.** The first family of remedies changes only how the next word is chosen. They run the model twice, once with some piece of evidence and once without (or once on the real image and once on a degraded one), and favour the words that the evidence makes more likely. In CT, SelfCue reads the findings off the model’s own internal state, writes them into the prompt, and contrasts the model’s predictions with and without that list. On CT-RATE this raises label F1 from 0.395 to 0.481, with a second fine-tuned copy of the generator and the same encoder. Its limit is the list: a finding the list gets wrong is pushed into the report just as hard as a finding it gets right.

### Contrastive decoding

All the methods in this section share one form. Two forward passes give two vectors of next-token logits, one from a stronger or better-informed branch, $\boldsymbol{\ell}^{+}$, and one from a weaker or less-informed branch, $\boldsymbol{\ell}^{-}$. Decoding uses

$$
\widetilde{\boldsymbol{\ell}} = \boldsymbol{\ell}^{+} + \alpha\,(\boldsymbol{\ell}^{+} - \boldsymbol{\ell}^{-}),
$$

where $\alpha \ge 0$ sets the strength. This is the form of classifier-free guidance, context-aware decoding, visual contrastive decoding and SelfCue; contrastive decoding and DoLa use the plain difference $\boldsymbol{\ell}^{+} - \boldsymbol{\ell}^{-}$, restricted to tokens the informed branch finds plausible. Tokens that the informed branch favours more than the uninformed one gain; tokens that both favour equally, such as the next word of a template, gain nothing. The methods differ in what the two branches are.

| Method | Informed branch | Uninformed branch | Intended effect |
|----|----|----|----|
| Contrastive decoding (Li et al. 2022b) | large language model | small language model | suppress generic text a small model also produces |
| Classifier-free guidance for text (Sanchez et al. 2023) | prompt with the condition | prompt without it | strengthen adherence to the prompt |
| Context-aware decoding (Shi et al. 2023) | with the context document | without it | make the output follow the context over prior knowledge |
| DoLa (Chuang et al. 2023) | final layer | an earlier layer | surface factual knowledge that emerges in later layers |
| Visual contrastive decoding (Leng et al. 2023) | original image | distorted image | suppress tokens the image does not support |
| SelfCue (Liang et al. 2026d) | prompt with the model’s own abnormality list | plain prompt | surface findings the hidden state holds |

Contrastive decoding returns the difference between the likelihood under a large LM (the expert) and a small LM (the amateur), with a constraint that ensures the outputs are plausible [Li et al. 2022b, abstract]. The constraint matters because amateur LMs are not always mistaken: small language models still capture many simple aspects of grammar and common sense [Li et al. 2022b, §3.1, ¶3], so penalising everything the amateur likes would reward implausible tokens; the constraint exploits the confidence of the expert to restrict the effect of the contrast when the expert is highly confident [Li et al. 2022b, §3.2, ¶1]. In classifier-free guidance, the strength is written $\gamma$: $\gamma = 0$ reduces to unconditional generation, $\gamma = 1$ to conditional generation, and $\gamma > 1$ overemphasises the conditioning [Sanchez et al. 2023, §2.1, ¶2]. Context-aware decoding amplifies the difference between the output probabilities with and without context [Shi et al. 2023, abstract], and is particularly effective in overriding a model’s prior knowledge when it contradicts the provided context [Shi et al. 2023, abstract], which describes the CT case: the prior is the normal template and the context is the evidence.

For images, visual contrastive decoding contrasts output distributions derived from original and distorted visual inputs [Leng et al. 2023, abstract]; P2.3 covers it as a faithfulness tool. DoLa contrasts the logits obtained from projecting later layers versus earlier layers to the vocabulary [Chuang et al. 2023, abstract]. OPERA works differently: it traces hallucination in multimodal models to generating tokens by focusing on a few summary tokens rather than all previous tokens, which leads to neglect of image tokens [Huang et al. 2023, abstract], and adds a penalty term on the logits during beam search, with a rollback strategy [Huang et al. 2023, abstract]. None of these general methods has been evaluated on 3D CT report generation in our set.

### SelfCue: contrast against the model’s own readout

SelfCue applies the conditional form with a condition taken from the model itself (Liang et al. 2026d). A probe reads the hidden state of §3; the authors threshold this abnormality readout and render the predicted abnormalities as a short sentence, the abnormality condition, which carries noisy information rather than ground truth [Liang et al. 2026d, §4.1, ¶1]. For the running example the condition might read “Findings to report: Lung nodule, Coronary artery wall calcification, Pericardial effusion.” The plain baseline cannot use a condition, because it has never seen a conditional prompt, so feeding it one would be out of distribution [Liang et al. 2026d, §4.1, ¶1]; the authors therefore train a second model, $M_{\mathrm{cond}}$, whose training set comes in three kinds of prompt: no condition, the ground-truth abnormalities, and the same labels degraded to the probe’s measured accuracy [Liang et al. 2026d, §4.1, ¶1], mixed 30% plain, 35% ground truth and 35% ground truth with the probe’s own error rates [Liang et al. 2026d, §5.1, ¶6].

At inference, both branches of $M_{\mathrm{cond}}$ see the same partial report, and decoding uses

$$
\widetilde{\boldsymbol{\ell}} = \boldsymbol{\ell}^{\mathrm{cond}} + \alpha\,(\boldsymbol{\ell}^{\mathrm{cond}} - \boldsymbol{\ell}^{\mathrm{plain}}),
$$

where α controls the contrast strength and is set to 0 on volumes whose condition mentions no abnormality [Liang et al. 2026d, §4.1, ¶2]. The combination promotes tokens the conditional branch favours more strongly and demotes those the plain branch favours more strongly [Liang et al. 2026d, §4.1, ¶2], and the next token is selected greedily and appended to both branches, so the two always continue from the same text [Liang et al. 2026d, §4.1, ¶2]. The gate at an empty condition has a reason: without it the contrast would amplify the sentence “no significant abnormality” against a plain branch that carries no condition at all [Liang et al. 2026d, §5.3.2, ¶1], and an empty condition means the readout found none, not that the volume is normal [Liang et al. 2026d, §4.1, ¶2]. Both settings, α = 1.0 and the threshold τ = 0.75, were chosen on the validation split [Liang et al. 2026d, §5.1, ¶6].

**Figure 2.** **One decoding step of the contrast rule.** Bars show the probability of four candidate next sentences after “Heart contour and size are normal.” under the plain branch, the conditional branch, and the combination at the chosen α; the greedy choice is boxed. With a correct condition (the scan has a small pericardial effusion), the conditional branch alone still prefers the template sentence that denies it (31% against 26%); at α = 1 the effusion sentence wins with 49%. With a wrong condition (no effusion, but the probe listed one), α = 0.5 still writes the denial (38% against 24%), and α = 1 writes the absent effusion (38% against 26%). Logits are illustrative, chosen by us; whole sentences stand in for the first token at which they differ. Rule from SelfCue’s Eq. 1.

Figure 2 shows the rule with a correct and with a wrong condition. In the correct case, conditioning moves probability toward the effusion sentence but not past the template, which matches the authors’ case study, where consolidation is present in both the reference and the condition and the baseline omits it [Liang et al. 2026d, Appendix 3.1, ¶1], and $M_{\mathrm{cond}}$ makes the description longer but still omits it, so the condition alone is not enough [Liang et al. 2026d, Appendix 3.1, ¶1]. The contrast doubles the shift. In the wrong case, it doubles the shift just as readily. In the authors’ words, given the condition, $M_{\mathrm{cond}}$ mentions 0.70 of the listed abnormalities that are present, and SelfCue raises this to 0.90; it pushes the listed abnormalities that are absent almost as far, from 0.61 to 0.86, so the probe’s errors pass into the reports [Liang et al. 2026d, §5.3.4, ¶2].

### Results on CT-RATE

| System (COLIPRI + Llama-3.1-8B)  | F1@0.5 | F1max | AUROC | GREEN |
|----------------------------------|--------|-------|-------|-------|
| $M_{\mathrm{base}}$                          | 0.395  | 0.482 | 0.739 | 0.466 |
| $M_{\mathrm{cond}}$ (condition, no contrast) | 0.430  | 0.514 | 0.762 | 0.510 |
| SelfCue (condition and contrast) | 0.481  | 0.542 | 0.775 | 0.510 |

The rows are from SelfCue’s Table 1 [Liang et al. 2026d, Table 1 (§4)]: $M_{\mathrm{cond}}$ [Liang et al. 2026d, Table 1 (§4)] and SelfCue [Liang et al. 2026d, Table 1 (§4)]. Because $M_{\mathrm{cond}}$ and SelfCue use the same model and the same condition and differ only in how they decode, the gain from the one to the other comes from the decoding rule [Liang et al. 2026d, §5.2, ¶2]. That gain is 0.051 F1@0.5 and 0.028 F1max here; the condition itself, against the baseline, contributes 0.035 and 0.032 (our arithmetic from the table). The decoding gain is mostly recall: on COLIPRI recall rises from 0.365 to 0.452 while precision moves from 0.590 to 0.577 [Liang et al. 2026d, §5.2, ¶3], from $M_{\mathrm{cond}}$ to SelfCue. GREEN does not move between them.

SelfCue’s authors also give the ceiling. Given the ground-truth labels as its condition, the same rule reaches 0.869 macro F1@0.5 against SelfCue’s 0.480, so what a report can say is bounded by what the readout gets right [Liang et al. 2026d, §6, ¶1]. The decoding rule is not the bottleneck; the probe is. The example in their appendix makes the same point at the scale of one scan: hiatal hernia is present in the reference but absent from the condition and from all four generated reports; the correction stops where the readout does [Liang et al. 2026d, Appendix 3.1, ¶1].

#### Choosing α and τ (research level)

The two hyperparameters move the threshold of §3 in opposite directions. A lower τ puts more findings into the condition (more recall, more false conditions); at τ = 0.90 the condition mentions none on 55% of volumes [Liang et al. 2026d, §5.3.1, ¶1], and at the other end at τ = 0.60 the contrast costs GREEN rather than gaining it, 0.475 against $M_{\mathrm{cond}}$’s 0.491 [Liang et al. 2026d, §5.3.1, ¶2]. α scales how far a condition entry moves the output, regardless of whether the entry is right. The robustness claim is that at every one of the 28 cells of the α–τ grid, SelfCue exceeds both $M_{\mathrm{base}}$ and $M_{\mathrm{cond}}$ on F1max [Liang et al. 2026d, §5.3.1, ¶1]. F1max re-chooses only the cut on the labeler’s probability (§3), not the generator’s writing threshold, so the grid result says the contrast makes the written reports separate scans with and without each finding better; it does not separate a better ranking in the hidden state from a lower writing threshold.

The cost is two forward passes per token. Decoding one report at a time, SelfCue takes 6.3 hours for the 1,564 validation volumes on one B200, while the distilled student under the vLLM serving engine writes all of them in 71 seconds [Liang et al. 2026d, §5.2, ¶5]; the comparison mixes the method with the serving stack, and §7 covers the student.

## 7. Training-time remedies

**In short.** The remedies that change training share one idea: make the findings explicit before the report is written, so that the language model’s job is to phrase them, not to decide them. A classifier decides which findings are present, with a loss that does not let common findings drown out rare ones, and its output is put into the prompt. The difficulty is training the writer to use such a list. If it is trained on perfect lists it learns to copy them, and if it is trained on noisy lists it learns to ignore them. Randomly deleting entries from the perfect lists during training, or training on lists with realistic errors, sits between the two. A distilled model can do the same work without a list at inference.

### Decoupled detection and generation

Three CT systems separate deciding from writing.

*CT-AGRG* (automated abnormality-guided report generation) (Piazza et al. 2024) uses two stages: multi-task classification with one head per anomaly; if an anomaly is detected, its representation is passed to a pre-trained GPT-2 that generates a description of it [Piazza et al. 2024, §4, ¶1]. Each label is called abnormal if its score exceeds a threshold, computed on the validation set, that maximises F1 [Piazza et al. 2024, §4.3, ¶1], which is the per-finding threshold of §3 set explicitly, and the final report concatenates the sentences for each predicted anomaly [Piazza et al. 2024, §4.3, ¶5]. Omission of a detected finding is impossible by construction; the report has no normal sentences to collapse onto, and no way to state anything the classifier was not trained on.

*CLarGen* (Maye-Lasserre et al. 2026) uses a Latent Query Transformer with 18 learnable pathology queries [Maye-Lasserre et al. 2026, §3 (paragraph heading 1), ¶1] on a frozen encoder, trained with a focal loss whose class weight $\alpha_c$ is the inverse class frequency [Maye-Lasserre et al. 2026, §3 (paragraph heading 1), ¶1]. Focal loss adds a modulating factor $(1 - p_t)^\gamma$ to the cross-entropy loss [Lin et al. 2017, §3.2, ¶2] so that it prevents the vast number of easy negatives from overwhelming training [Lin et al. 2017, abstract]; the inverse-frequency weight corresponds to the prevalence re-weighting of Figure 1, and the factor $(1 - p_t)^\gamma$ further down-weights examples already classified well. A frozen language model then receives the predicted pathology labels, retrieved exemplar reports, and available patient metadata [Maye-Lasserre et al. 2026, §3 (paragraph heading 3), ¶1], with the instruction do not contradict the expert labels or invent findings [Maye-Lasserre et al. 2026, A1.F1.p2]. The authors explain the frozen language model: fine-tuning on a small, imbalanced dataset risks degrading medical reasoning, and a frozen LLM avoids learning dataset-specific shortcuts that cause template collapse [Maye-Lasserre et al. 2026, §3 (paragraph heading 3), ¶1]. The result is a flat prevalence profile: Surv_rare = 0.628 against Surv_common = 0.622, recovering rare findings at essentially the same rate as common ones [Maye-Lasserre et al. 2026, §5.2, ¶1].

*Dia-LLaMA* (Chen et al. 2024b) puts a diagnosis into the prompt as text. Its authors compared three ways of doing this and found that the text prompt gave the most significant improvement over no prompt, while token and feature prompts appear to degrade performance [Chen et al. 2024b, §3.3, ¶3]: the language model uses a finding better when it is written in words than when it is a vector. Its disease prototypes, a memory of per-disease features, are meant for imbalance; the authors report that the method can alleviate the challenge presented by data imbalance [Chen et al. 2024b, §3.3, ¶2].

### DCP-PD: shortcut and neglect

When the findings are put into the prompt of a fine-tuned generator, as in DCP-PD (discriminative cue prompting with prompt dropout) (Wang et al. 2026a), the training prompts decide how the generator treats them. The generator receives projected image tokens, a templated prompt that summarises predicted findings, and an instruction [Wang et al. 2026a, §3.4, ¶1], and because it is trained on the templated format rather than on any specific model’s outputs, different discriminative models can be swapped in at inference without retraining [Wang et al. 2026a, §3, ¶1].

The question is which findings to put in the training prompts. The authors find two failures, one at each extreme: clean cues push the VLM close to classifier-level performance, but at the cost of shortcut reliance, whereas noisy predicted cues lead to cue neglect [Wang et al. 2026a, §4.3, ¶7].

- *Shortcut.* Training with ground-truth cue prompts may induce shortcuts, where the model copies cue text instead of grounding predictions in the visual input [Wang et al. 2026a, §3, ¶1]. With no cues at test time, such a model scores F1 0.094 at recall 0.071 [Wang et al. 2026a, Table 2 (§4)], far below the cue-free base model’s 0.440: it no longer reads the image.
- *Neglect.* Training on the classifier’s own predictions does the opposite: DCP-1-guided training achieves F1 0.438, nearly identical to the base VLM (0.440); the generator tends to under-utilise predicted cues even when the same cue format is given at inference [Wang et al. 2026a, §4.3, ¶7]. A generator that has learned that cues are often wrong learns to ignore them.

The remedy is prompt dropout, applied to the ground-truth cues during training: each predicted finding or attribute entity is independently dropped with probability $p$, and the remaining entities are converted into a text prompt [Wang et al. 2026a, §3.5, ¶2], which encourages the model to rely on visual inputs when cues are incomplete [Wang et al. 2026a, §3, ¶1]. The authors use a dropout rate of 0.3 in all main-paper experiments [Wang et al. 2026a, §4.2, ¶2].

**Figure 3.** **Prompt dropout trades cue copying against cue use.** Each line is one test-time cue source for generators trained on ground-truth cues with dropout rate p. Without dropout, removing the cues at test time drops F1 to 0.094 (recall 0.071), below the cue-free base model’s 0.440 (dashed). At p = 0.3, cue-free F1 recovers to 0.366, and with cues from the stronger classifier (DCP-2) F1 is 0.603. Ground-truth cues lose more as p grows, from 0.944 to 0.830. Data from DCP-PD’s Table 7; single runs, no intervals.

Figure 3 shows the trade-off the authors describe: prompt dropout reliably breaks shortcut reliance, even at p = 0.1, and increasing p further improves robustness to missing cues, while very large dropout can slightly reduce performance under cue-guided inference [Wang et al. 2026a, §4.3, ¶2]. The line for realistic cues (DCP-2) is almost flat in $p$, at 0.58 to 0.61. Dropout chiefly protects against cues going missing; it does little for performance with the cues one would actually deploy. And the model still copies its cues: the main DCP-PD result, 0.603, is close to the 0.600 of a cue-only language model that sees no image [Wang et al. 2026a, Table 8 (§4)], which the authors read as cue prompts alone driving strong performance on standard benchmarks, suggesting that such coarse metrics may be partially shortcut by cue-conditioned generation [Wang et al. 2026a, §4.3, ¶6]. Where the image does matter is location: DCP-PD VLM consistently outperforms the cue-only model on lobar-level localisation questions [Wang et al. 2026a, §4.3, ¶5].

### SelfCue-KD: distillation of the readout

SelfCue (§6) needs a probe and two passes at inference. Its authors remove both by sequence-level knowledge distillation, with SelfCue as the teacher [Liang et al. 2026d, §4.2, ¶1]. Sequence-level knowledge distillation, as Kim and Rush introduced it, replaces the teacher distribution with its mode [Kim and Rush 2016, §3.2, ¶4]: the student is trained by cross-entropy on the teacher’s generated outputs, and the approach seems to eliminate the need for beam search [Kim and Rush 2016, abstract]. Here the teacher’s outputs are reports written with the contrast, and the teacher is told which abnormalities to mention and the student is not, so the student has to infer them from the image [Liang et al. 2026d, §4.2, ¶2].

Whether this works depends on where the teacher’s conditions come from. A probe applied to its own training data is too accurate, so the authors split the training volumes into five folds and fit a separate probe on each set of four, so every training volume is paired with a report whose condition came from a probe that never saw it [Liang et al. 2026d, §4.2, ¶1]. The alternative, random noise, fails: writing the teacher corpus under injected noise lowers the student’s F1max by 0.063, and the student mentions 1.53 abnormalities per volume instead of 2.25 [Liang et al. 2026d, §5.3.3, ¶1], because injected noise is independent of the volume, so nothing in the image tells the student where the condition errs, whereas cross-fitted errors fall on the volumes the probe finds hard [Liang et al. 2026d, §5.3.3, ¶1]. This is DCP-PD’s cue neglect in another form: errors that the image cannot predict teach the student to ignore the findings.

The student reaches 0.462 F1@0.5 and 0.534 F1max, within 0.020 and 0.008 of its teacher, with the same GREEN [Liang et al. 2026d, §5.2, ¶5], and it is more selective than $M_{\mathrm{cond}}$, which reads the condition [Liang et al. 2026d, §5.3.4, ¶2]: it mentions more of the listed abnormalities that are present, 0.73, fewer of those that are absent, 0.58, and three times as many of the present abnormalities the condition leaves out, 0.11 against 0.04 [Liang et al. 2026d, §5.3.4, ¶2]. $M_{\mathrm{cond}}$’s figures are 0.70, 0.61 and 0.04; the teacher, SelfCue, reaches 0.90 and 0.86 on the listed findings (§6). The student is more selective than $M_{\mathrm{cond}}$, follows the condition far less than its teacher, and finds more of what the condition misses.

#### Encoder alignment during fine-tuning (research level)

A different training-time remedy targets the representation the language model reads. The Generative-InfoNCE framework, evaluated on CT and MRI, adds a joint generative-contrastive objective that maintains contrastive alignment across all training stages [Shukla et al. 2026 (MLMI), ¶5 of the extracted text]. On a GPT-4o judge score out of 10, the purely generative configuration (0, 0) scores 4.78 on the validation set [Shukla et al. 2026 (MLMI), ¶25 of the extracted text], the balanced (0.5, 0.5) configuration 5.44 [Shukla et al. 2026 (MLMI), ¶27 of the extracted text], the maximal (0.9, 0.9) configuration 5.16 [Shukla et al. 2026 (MLMI), ¶27 of the extracted text], and the chosen setting (0.7, 0.9) 5.65 [Shukla et al. 2026 (MLMI), ¶27 of the extracted text], all on the validation set; that setting scores 5.49 on the test set, below. The judge’s four dimensions include critical findings (0–3) and anatomical coverage (0–3) [Shukla et al. 2026 (MLMI), ¶24 of the extracted text], so the score mixes omission with other qualities, and no label F1 is reported. The authors attribute the weakness of native 3D baselines to pure generative fine-tuning that induces clinical drift and semantic collapse [Shukla et al. 2026 (MLMI), ¶46 of the extracted text]; this is their interpretation of test-set scores of 3.09 and 4.19 against their 5.49, not a measurement of collapse.

## 8. Verification and revision

**In short.** A third family of remedies leaves the report generator alone and checks its output afterwards. An editing step compares the draft with evidence the generator did not produce (organ measurements from a segmentation model, scores from separate classifiers) and changes the sentences that disagree. The one CT study in our set learns the editing rules from data and keeps them as a readable list. Its gains are large for a draft that misses many findings and small for a draft that already finds them, and its own measurements show the price: the edited reports add findings that the reference does not contain. Rules learned from the draft text alone, without independent evidence, achieved almost nothing.

### Self-verification

The simplest verifier is the model itself. Chain-of-Verification has the model first draft a response, then plan verification questions to fact-check the draft, answer those questions independently so the answers are not biased by other responses, and generate a final verified response [Dhuliawala et al. 2023, abstract]. For a report, the questions would be “Is there a pericardial effusion?” and so on, one per finding.

The threshold argument of §3 predicts a limit. If the model’s posterior for the pericardial effusion is 0.3, asking it a yes-or-no question about the effusion gets “no”, the same decision the report made. Self-verification helps when the error lies in the writing (the model knows, but the template carried it past), and not when the evidence is weak. The nearest CT evidence is consistent with this, though it tests a narrower thing. In the rule-bank study’s draft-only ablation, the learning agent sees no image: it constructs rule conditions from report length, abnormality counts and RadBERT scores extracted from the draft [Liang et al. 2026e, Appendix 4.1, ¶1], and gains almost nothing; even without medical plausibility review, CE-F1 gains remain limited to 0.2 points for SelfCue-KD and 0.3 points for NV-Reason-CT [Liang et al. 2026e, §4.3, ¶1], and draft-only learning provides insufficient information for learning effective revision rules [Liang et al. 2026e, §4.3, ¶1]. That shows that draft statistics cannot recover missing findings; whether a VLM that re-asks itself with the scan in view (image-conditioned CoVe) can surface what its hidden state holds has not been tested on 3D CT in our set.

### Revision with independent evidence

The rule-bank study starts from the same observation as this lecture: vision–language models can generate fluent radiology reports from 3D chest CT scans, yet they may still omit abnormalities or misstate findings [Liang et al. 2026e, abstract]. Its authors propose an agent system that learns a revision policy represented as an executable rule bank for each report model [Liang et al. 2026e, abstract].

The evidence comes from two independent sources: classification models trained on FlexiCT, HLIP and ASAP features [Liang et al. 2026e, §3.2 (paragraph heading 1), ¶1], and image measurements derived from TotalSegmentator v2 masks and CT intensities in Hounsfield units [Liang et al. 2026e, §3.2 (paragraph heading 2), ¶1]. A measurement is not a diagnosis, because diagnostic meaning also depends on patient-specific characteristics [Liang et al. 2026e, §3.2 (paragraph heading 2), ¶1], and the evidence can be wrong, so a disagreement between the evidence and the draft does not by itself justify a change [Liang et al. 2026e, §3.1, ¶1].

Rules are learned in a loop. The LLM proposes candidate rules by selecting a target finding, an edit, an evidence value and a comparison direction; code searches evidence thresholds on learning cases [Liang et al. 2026e, §3.3, ¶1], and candidates are kept on three criteria: sufficient support across learning cases, report quality assessed by GREEN, and correctness of revisions to abnormality statements [Liang et al. 2026e, §3.3, ¶2]. In particular, label-based additions and removals must improve CE-F1, with at least 50% precision against reference labels additionally required for additions [Liang et al. 2026e, Appendix 1.2, ¶1]. At test time an editor applies the bank; unedited sentences are preserved, and each change is linked to the rule that triggered it [Liang et al. 2026e, abstract], and the editor may abstain and leave the draft unchanged [Liang et al. 2026e, §3.4, ¶1].

For the running example, a rule of the form “if the pericardial-effusion classifier score exceeds a learned threshold and the draft denies or omits the effusion, replace the denial with ‘small pericardial effusion’, or add that sentence if the draft is silent” would fix the template’s error; the study’s addition rules are written this way, for example the cardiomegaly addition addresses existing negative statements and avoids repeated additions [Liang et al. 2026e, Appendix 3.2, ¶1]. The same rule fires on every scan above the threshold, which is where the 50% precision requirement comes in.

### Results

The study reports four clinical scores. Abnormality detection is measured by CE-F1 and CRG [Liang et al. 2026e, §4.1 (paragraph heading 3), ¶1], the Clinical Report Generation (CRG) score [Maye-Lasserre et al. 2026, §4 (paragraph heading 3), ¶3], a second label-based score; GREEN is as in the Background; and CT-FineBench evaluates answers to questions about findings and their attributes [Liang et al. 2026e, §4.1 (paragraph heading 3), ¶1]. All are in points.

| CT-RATE                  | CE-F1 | CRG  | GREEN | CT-FineBench |
|--------------------------|-------|------|-------|--------------|
| SelfCue-KD draft         | 46.2  | 43.9 | 50.5  | 26.2         |
| SelfCue-KD + rule bank   | 57.7  | 51.9 | 49.8  | 41.4         |
| NV-Reason-CT draft       | 63.0  | 54.0 | 45.8  | 44.9         |
| NV-Reason-CT + rule bank | 63.9  | 54.9 | 45.9  | 44.7         |

The rows are the study’s Table 1 [Liang et al. 2026e, Table 1 (§3)]: SelfCue-KD revised [Liang et al. 2026e, Table 1 (§3)], NV-Reason-CT draft [Liang et al. 2026e, Table 1 (§3)] and revised [Liang et al. 2026e, Table 1 (§3)]. For SelfCue-KD, revision increases CE-F1 by 11.5 points (CI 10.48–12.57) [Liang et al. 2026e, §4.2, ¶1]; the gain holds across five draft-sampling seeds [Liang et al. 2026e, abstract], +10.67 ± 0.80 for SelfCue-KD and +0.72 ± 0.33 for NV-Reason-CT [Liang et al. 2026e, Table 6 (§4)]. The rule bank revises 85.0% of SelfCue-KD drafts and 25.9% of NV-Reason-CT drafts [Liang et al. 2026e, §4.2, ¶1].

The asymmetry follows from §3. SelfCue-KD’s draft omits much (CE-F1 46.2), so independent evidence has much to add; NV-Reason-CT’s draft already finds most of what the classifiers can find (63.0), so the rules have little room. The authors conclude that evidence sources alone do not determine revision benefits; the decisions governing their use must account for the report model’s existing strengths and errors [Liang et al. 2026e, §4.4 (paragraph heading 1), ¶1].

### Added false findings

On the changed reports, SelfCue-KD’s macro recall rises from 43.4 to 60.1 and macro precision from 57.5 to 58.4 [Liang et al. 2026e, Table 2 (§4)], while false findings per report rise from 1.22 to 1.71 and missing findings fall from 3.32 to 3.01 [Liang et al. 2026e, Table 2 (§4)]. CE-F1 and GREEN disagree here: these benefits are accompanied by more false findings in SelfCue-KD, helping explain the small decrease in its overall GREEN score [Liang et al. 2026e, §4.2, ¶2]. Macro precision over the 18 labels holds, because the added findings are right often enough for those labels; GREEN counts every added statement against the reference report, including the ones a reference radiologist did not write.

**Figure 4.** **How strict the revision rules are.** Each point is a rule bank learned with a given minimum precision that addition rules must reach on the learning cases. For SelfCue-KD, raising the requirement from 50% (the default) to 70% cuts the share of changed drafts from 85.0% to 49.1% and the CE-F1 gain from +11.50 to +6.02 points, and moves the GREEN change from −0.69 to +0.08. NV-Reason-CT changes fewer drafts at every setting and gains at most +1.14. Data from the rule-bank study’s Table 5; one bank per setting, no intervals.

Figure 4 shows that the trade-off is adjustable. For SelfCue-KD, raising the threshold from 50% to 70% reduces the proportion of reports revised from 85.0% to 49.1%, with the CE-F1 gain decreasing from 11.5 to 6.0 points [Liang et al. 2026e, §4.4 (paragraph heading 3), ¶1]. The precision requirement plays the role of the threshold in Figure 1: lower means more findings stated and more of them wrong.

#### Risk by edit type (research level)

The authors checked edits by type, with an LLM reviewer (Claude Sonnet 5.5) assessing each edit against the reference report [Liang et al. 2026e, §4.5, ¶1], not a radiologist. Measurements are safe: for measurement-based detail edits, contradiction rates are 0.3% for SelfCue-KD and 2.4% for NV-Reason-CT [Liang et al. 2026e, §4.5, ¶1]. Removals by classifier are not: classifier-based removals require greater caution: 45.6% contradict the reference for NV-Reason-CT [Liang et al. 2026e, §4.5, ¶1]. A removal turns a statement of presence into absence; for a report model that already finds most findings, a classifier that disagrees is wrong nearly half the time. For specific findings, measurements can be decisive: rules using liver attenuation improve reference-based F1 for hepatic steatosis from 34.5 to 56.4 for SelfCue-KD and from 0.0 to 51.0 for NV-Reason-CT [Liang et al. 2026e, §4.3, ¶2].

Two further limits are stated by the authors. The editor receives evidence values rather than images and cannot visually reassess such cases [Liang et al. 2026e, §5, ¶3], and the test set is not clean: the test results reflect evaluation on a public benchmark that was inspected during method development [Liang et al. 2026e, §4.1 (paragraph heading 4), ¶1]. The SelfCue authors make a similar disclosure: CT-RATE has no test split, so their Table 1 is scored on the same validation split its settings were chosen on [Liang et al. 2026d, §5.4, ¶1]. §9 returns to what this means for comparison.

## 9. Results side by side

**In short.** Every remedy in this lecture was tested on CT-RATE, and most report the same label F1. The numbers still cannot be lined up into one ranking. The same older model is reported at three very different F1 values by three papers, depending on which labeler and which threshold each used. Some methods choose their threshold to maximise F1, others use a fixed one. Two of the main papers chose their settings on the split they report on, because CT-RATE has no separate public test set. Within one paper and one protocol, the comparisons are sound; across papers, differences of a few points are not.

### Reported F1 of CT2Rep

CT2Rep (Hamamci et al. 2024a) is the oldest CT-RATE report generator in this lecture, and three papers report its label F1:

| Source | Precision | Recall | F1 | Labeler and threshold |
|----|----|----|----|----|
| CT2Rep’s own paper | 0.749 | 0.548 | 0.534 | CXR-Bert fine-tuned on 18 abnormalities |
| CT-AGRG’s reproduction | 0.416 | 0.381 | 0.367 | RadBERT labeler; five runs, mean |
| DCP-PD’s table, citing BTB3D | 0.435 | 0.128 | 0.160 | RadBERT report classifier |

The values: CT2Rep’s own Table 1 [Hamamci et al. 2024a, Table 1 (§3)], computed with a CXR-Bert model fine-tuned for multi-label classification of reports on 18 abnormalities [Hamamci et al. 2024a, §3, ¶1]; CT-AGRG’s reproduction [Piazza et al. 2024, Table 1 (§4)], given in percent (Piazza et al. 2024); and DCP-PD’s table [Wang et al. 2026a, Table 4 (§4)]. The spread, from 0.160 to 0.534 for one model, is larger than any gain claimed by any remedy in this lecture. It comes from the labeler, the threshold, whether F1 is macro or another average, and which checkpoint was run.

### Thresholds

Two different thresholds go under the same column name in these tables (§3). CT-AGRG chooses each label’s classifier threshold to maximise F1 on a validation set [Piazza et al. 2024, §4.3, ¶1], which is carved from the training data (3,075 volumes), with testing on 3,039 volumes [Piazza et al. 2024, §3, ¶1], and then reads the generated report with the RadBERT labeler [Piazza et al. 2024, §6.1, ¶1]. That tunes the first threshold, which decides what gets written. SelfCue’s F1max tunes the second, the cut on the labeler’s probability, on the reports being scored. SelfCue’s authors nevertheless list CT-AGRG as the only eligible work that reports F1max, 0.501, against 0.542 for SelfCue and 0.534 for SelfCue-KD [Liang et al. 2026d, §5.2, ¶6], so this comparison puts two kinds of tuned threshold side by side. Tuning the first threshold matters in itself: at AUROC 0.85, the macro F1 over the running example’s four findings is 0.49 at the more-likely-than-not threshold and 0.57 at the best per-finding thresholds (our derivation). Most other papers report F1 at a fixed labeler cut of 0.5.

### Methods under one protocol

SelfCue’s authors set out an explicit eligibility rule for comparison: a system must evaluate on the official CT-RATE validation split, score against the whole report, report at least one of clinical F1 or GREEN, read abnormalities with the official RadBERT weights and score with the official GREEN weights; the numbers are those each paper published itself [Liang et al. 2026d, §5.1, ¶5]. Under that rule, and adding the other papers of this lecture with their protocol differences:

| Method | Remedy type | Language model | CT-RATE F1 | Protocol notes |
|----|----|----|----|----|
| CT-CHAT | none (baseline) | fine-tuned | 0.184 / 0.189 / 0.184 | SelfCue / CLarGen / rule-bank tables |
| $M_{\mathrm{base}}$ (SelfCue baseline) | none | Llama-3.1-8B, LoRA | 0.395 | F1@0.5 |
| SelfCue | decoding | Llama-3.1-8B, LoRA | 0.481 | F1@0.5; settings chosen on the reported split |
| SelfCue-KD | training (distillation) | Llama-3.1-8B, LoRA | 0.462 | F1@0.5 |
| CLarGen | training (decoupled) | Llama-3.1-8B / MedGemma-27B, frozen | 0.472 / 0.486 | CLarGen’s Table 5; the 0.486 main result is a mean of three runs |
| CT-AGRG | training (two-stage) | GPT-2 | 0.501 | classifier thresholds maximising F1 on a validation split carved from training; all 3,039 volumes |
| DCP-PD | training (cue prompts) | LLaMA-3 8B | 0.603 | cues from a stronger classifier (DCP-2); trained on structured reports |
| SelfCue-KD + rule bank | revision | SelfCue-KD draft (0.462) + gpt-oss-120b editor | 0.577 | test split inspected during development |
| NV-Reason-CT + rule bank | revision | NV-Reason-CT draft (0.630) + gpt-oss-120b editor | 0.639 | as above; the draft model is from a separate study |

Sources: CT-CHAT 0.184 in SelfCue’s Table 1 [Liang et al. 2026d, Table 1 (§4)], 0.189 in CLarGen’s [Maye-Lasserre et al. 2026, Table 1 (§5)], and 18.4 in the rule-bank table [Liang et al. 2026e, Table 1 (§3)]; CLarGen 0.472 with Llama-3.1-8B and 0.486 with MedGemma-27B as writer [Maye-Lasserre et al. 2026, Table 5 (§5)], the same values SelfCue’s authors cite (Liang et al. 2026d); DCP-PD 0.603 [Wang et al. 2026a, abstract]; the rule-bank rows from §8 (Liang et al. 2026e).

Three comparisons in the table are sound. SelfCue against $M_{\mathrm{cond}}$ and $M_{\mathrm{base}}$ is within one paper, on one protocol, with a standard deviation across seeds of at most 0.012 on every measure [Liang et al. 2026d, §5.4, ¶1]. The rule bank against its own drafts is within one paper, with seeds and an interval. DCP-PD’s cue variants are within one paper, but single runs. The cross-paper comparisons are weaker. SelfCue and CLarGen are within 0.005 when both use MedGemma-27B: CLarGen reports 0.486 against 0.481 for SelfCue on the same backbone [Liang et al. 2026d, §5.2, ¶6], less than SelfCue’s largest seed standard deviation of 0.012. DCP-PD’s 0.603 uses a classifier stronger than SelfCue’s probe; its own cue-free base model scores 0.440, against SelfCue’s baseline 0.395, so part of the difference lies in the base system; that base model is trained on structured reports, which alone moves it from 0.427 to 0.440 [Wang et al. 2026a, Table 6 (§4)]. And the rule-bank numbers are on a test set the authors inspected during development.

#### Reuse of the validation split (research level)

CT-RATE releases a training and a validation split; the validation split serves as test set for every paper here. Two papers state the consequence. SelfCue’s settings were chosen on the same validation split its Table 1 is scored on [Liang et al. 2026d, §5.4, ¶1]; the authors carved 3,000 training volumes out by patient, trained on the remaining 21,128 at three seeds, and all three seeds landed on the same setting [Liang et al. 2026d, §5.4, ¶1]; there SelfCue gains 0.059 F1@0.5 and 0.031 F1max over $M_{\mathrm{cond}}$, against 0.052 and 0.028 in the main comparison [Liang et al. 2026d, §5.4, ¶1]. The rule-bank authors developed measurement definitions, edit operations and addition wording through exploratory analyses that included the public CT-RATE test set [Liang et al. 2026e, §4.1 (paragraph heading 4), ¶1], so the test results reflect evaluation on a public benchmark that was inspected during method development [Liang et al. 2026e, §4.1 (paragraph heading 4), ¶1]. Neither disclosure invalidates the results; both mean that only a second dataset would test the results independently. DCP-PD reports one: on Rad-ChestCT it raises F1 from 0.266 to 0.503 [Wang et al. 2026a, abstract], the only out-of-distribution report-generation result among the remedies here. The 0.266 is the prior BTB3D-16 baseline; DCP-PD’s own cue-free base model already reaches 0.395 there, and 0.477 and 0.503 with the two classifiers’ cues [Wang et al. 2026a, Table 5 (§4)].

#### Limits of label F1 for comparison (research level)

All the F1 values above share the blind spots of §1 and §4: none sees negation as distinct from omission, and none sees laterality. A remedy that writes “small right pleural effusion” for a left one gains as much CE-F1 as one that writes the correct side. GREEN is reported by SelfCue and the rule-bank study, and it moves differently from CE-F1 in both: flat from $M_{\mathrm{cond}}$ to SelfCue, and slightly down after revision for SelfCue-KD. A reader choosing between remedies should weight GREEN, the location question sets of DCP-PD where available, and the prevalence-stratified recall of CLarGen, not the CE-F1 column alone.

## 10. Summary

**In short.** On CT-RATE, report generators lose findings at the moment the language model turns its internal state into words, and they lose rare findings most. Three kinds of remedy exist: choose words differently, train the writer on an explicit list of findings, or check the finished report against independent evidence. Each raises label F1 substantially, each is limited by the quality of the findings list it relies on, and each moves the residual risk from missed findings toward invented ones. The usual metric cannot see two of the five failures at all.

- Five failures arise on the language side: omission, hallucinated findings, negation errors, laterality or location errors, and template collapse; overconfidence is a property of how any of them is stated (§1). CT-RATE label F1 sees omission and hallucination among 18 findings; it scores a denial the same as an omission and cannot see the side.
- Published end-to-end generators on CT-RATE reach macro F1 below 0.20 with high word-overlap scores. One writes the same normal report for 28.9% of scans; the rarest quartile of findings is recalled at 0.000 to 0.088; a stronger encoder raises a classifier’s F1 from 0.385 to 0.512 and leaves the generator at 0.184 to 0.193 (§2).
- The language model’s hidden state ranks scans by finding at macro AUROC 0.848; the report reaches 0.739 (§3). A calibrated model that states a finding when it is more likely than not needs a likelihood ratio of $(1-\pi)/\pi$: 13.3 for a finding of 7% prevalence and 1.2 for one of 45%. At AUROC 0.85 this gives recall 0.15 and 0.72, and a binarised report AUROC of 0.57 and 0.77 (our derivation). Omission concentrated on rare findings is what greedy decoding of a calibrated model produces.
- Decoding-time contrast (SelfCue) amplifies what a condition adds over the plain prompt: F1@0.5 0.430 → 0.481 at a fixed model and condition, gains concentrated on the rarest findings, and an upper bound of 0.869 with a perfect condition. Absent findings in the condition are pushed into the report almost as far as present ones (0.61 → 0.86 against 0.70 → 0.90) (§6).
- Training on explicit findings separates deciding from writing. Clean cues teach copying (cue-free F1 0.094); noisy predicted cues teach neglect (0.438 against 0.440); prompt dropout at p = 0.3 restores cue-free F1 to 0.366 and keeps 0.603 with good cues. Distillation from cross-fitted conditions removes the probe at inference within 0.020 F1 of the teacher; volume-independent noise does not work (§7).
- Revision with independent evidence adds 11.5 CE-F1 points to a draft that omits much and 0.9 to one that does not; it raises false findings per changed report from 1.22 to 1.71 and lowers GREEN slightly. Draft-only rules gain at most 0.3 points (§8).
- Across papers, the same model is reported at F1 0.160, 0.367 and 0.534; thresholds, labelers and split use differ. Within-paper comparisons are sound; cross-paper differences of a few points are not (§9).

## 11. Open problems

1.  **Negation errors measured separately.** No CT paper in this lecture separates “the report denies a present finding” from “the report omits it”. A sentence-level labeler with present, absent-stated, uncertain and not-mentioned states, of the kind CheXpert introduced, applied to generated CT reports would show whether remedies convert omissions, denials or both, and whether a template’s denial sentences are the main carrier of rare-finding errors.
2.  **Laterality as a metric.** Side and lobe are invisible to CT-RATE labels. DCP-PD’s question sets are the one direct measurement in our set. A side-aware label set for the 18 findings, or GREEN’s location category reported per finding, would let every remedy be checked for whether it trades omissions for wrong-side statements.
3.  **Calibration of findings.** None of the CT report generators reports whether its implicit probabilities for findings are calibrated, or whether hedged sentences are right as often as their hedges imply. The test of §5 (the probe’s reliability diagram beside the report’s statement-rate curve) needs only a probe and the generated reports, and has not been run.
4.  **Remedies combined.** SelfCue-KD drafts are revised by the rule bank, so two remedies have been stacked once, with gains that add (46.2 → 57.7). Whether decoding-time contrast, cue-prompted training and revision address the same errors or different ones has not been measured per finding.
5.  **The readout as the limit.** SelfCue reaches 0.869 with a perfect condition and 0.481 with its probe; DCP-PD’s cue-only language model nearly matches its full model on 18-finding macro F1, though not on lobe localisation. In both, the writer is no longer the bottleneck; the classifier is. Report-generation progress on CT-RATE may now be classification progress, and a benchmark that separates the two (a fixed classifier, a varying writer, and the reverse) would say how much is left on the language side.
6.  **A second dataset.** Two of the main studies chose settings on the split they report, and only DCP-PD reports report generation out of distribution. Template collapse may be stronger on CT-RATE’s single-institution template than elsewhere; the prevalence-stratified measurements of §2 have not been repeated on another CT report corpus.

## 12. Check yourself

1.  A report says “No pleural effusion.” for a scan with a small left pleural effusion. Which of the five failure modes is this, and how does the CT-RATE labeler score it compared with a report that does not mention the pleura?
2.  A corpus of generated reports uses one bigram half the time and spreads the other half evenly over 1,000 bigrams. What are its count of distinct bigrams and its effective bigram vocabulary $2^{H_2}$? What does the difference show?
3.  CLarGen’s end-to-end VLM scores F1 0.189 with CT-CLIP and 0.193 with HLIP, while a classifier on the same encoders scores 0.385 and 0.512. What does this rule out as the main cause of omission?
4.  At AUROC 0.85 ($d' = 1.47$), compute the more-likely-than-not threshold $t^\ast$ and the recall for pleural effusion ($\pi = 0.121$).
5.  What likelihood ratio does a calibrated model need before it states coronary artery wall calcification ($\pi = 0.248$) under greedy decoding?
6.  A report states a finding or not. Show that its AUROC for that finding equals the mean of recall and specificity. Using question 4 and a false-positive rate of 0.018, compute it.
7.  Why can a change of training checkpoint move F1@0.5 three to four times as much as F1max? Which of the two thresholds in scoring a report does F1max re-choose?
8.  In Figure 2’s correct case, the logits of the template sentence and the effusion sentence are 2.0 and 0.2 in the plain branch and 1.2 and 1.0 in the conditional branch. Compute the combined logits at α = 1 and say which sentence greedy decoding writes.
9.  SelfCue’s teacher writes listed-but-absent findings 86% of the time. Why does that not mean its distilled student hallucinates at the same rate? What would make it do so?
10. A generator trained on ground-truth cue prompts scores F1 0.944 with ground-truth cues and 0.094 without. Which DCP-PD failure is this, and what test exposed it?
11. The rule bank adds 11.5 CE-F1 points to SelfCue-KD and 0.9 to NV-Reason-CT. Give two reasons from this lecture for the difference.
12. Three papers report CT2Rep’s F1 as 0.534, 0.367 and 0.160. Name three protocol choices that could produce such a spread.

Answers

1.  A negation error: the report denies a present finding. The CT-RATE labeler scores it absent, the same as an omission, because conditions not referenced are absent and a denied condition is absent too (§1, §4).
2.  Distinct bigrams: 1,001. Entropy: $H = 0.5 \log_2 2 + 0.5 \log_2 2000 = 0.5 + 5.48 = 5.98$ bits, so effV ≈ 63. The raw count suggests a large repertoire; the frequency-weighted count shows that one bigram dominates (§2).
3.  Weak visual features. The encoders carry more information as they improve, and the classifier uses it; the generator does not. The loss lies in generation (§2).
4.  $t^\ast = 0.733 + \ln(0.879/0.121)/1.466 = 0.733 + 1.983/1.466 = 2.09$. Recall $= 1 - \Phi(2.09 - 1.47) = 1 - \Phi(0.62) = 0.27$ (§3).
5.  $(1 - 0.248)/0.248 = 3.0$: the evidence must make the scan three times as likely under “present” as under “absent” (§3).
6.  A binary score has an ROC curve with one interior point (FPR, recall). The area under the two straight segments is $(\text{recall} + 1 - \text{FPR})/2$, the mean of recall and specificity. Here $(0.27 + 0.982)/2 = 0.63$ (§3).
7.  F1max re-chooses the cut on the labeler’s probability per finding, not the generator’s writing threshold. Checkpoints differ in how often they write each finding; with graded labeler probabilities, a per-finding cut absorbs part of that difference, while the fixed cut at 0.5 passes it straight into F1@0.5 (§3, §9).
8.  Template: $1.2 + (1.2 - 2.0) = 0.4$. Effusion: $1.0 + (1.0 - 0.2) = 1.8$. The effusion sentence wins (§6).
9.  The student does not see the condition; it must infer the findings from the image. Because the teacher’s conditions were cross-fitted, its errors fall on volumes the probe finds hard, which the image partly reveals; the student mentions 0.58 of the listed-but-absent findings. Volume-independent injected noise would give it nothing to learn from and, in the authors’ test, made it mention fewer findings overall (§7).
10. Shortcut reliance: the generator copies the cues. Removing the cues at test time exposed it (§7).
11. SelfCue-KD’s draft omits more (CE-F1 46.2 against 63.0), so the evidence has more to add; and for NV-Reason-CT, edits that remove findings on classifier evidence contradict the reference 45.6% of the time, so few edits pass the rules; one consequence is that only 25.9% of its drafts change, against 85.0%. The authors’ summary: benefits depend on the report model’s existing strengths and errors (§8).
12. The labeler (CXR-Bert fine-tuned by the authors against the official RadBERT); the threshold (fixed against tuned on validation) and averaging; the checkpoint or reproduction (published weights against retrained) (§9).

## References

- Burns et al. 2022. Discovering Latent Knowledge in Language Models Without Supervision. https://arxiv.org/abs/2212.03827
- Chen et al. 2024b. Dia-LLaMA: Towards Large Language Model-driven CT Report Generation. https://arxiv.org/abs/2403.16386
- Chuang et al. 2023. DoLa: Decoding by Contrasting Layers Improves Factuality in Large Language Models. https://arxiv.org/abs/2309.03883
- Dhuliawala et al. 2023. Chain-of-Verification Reduces Hallucination in Large Language Models. https://arxiv.org/abs/2309.11495
- Guo et al. 2017. On Calibration of Modern Neural Networks. https://arxiv.org/abs/1706.04599
- Hamamci et al. 2024a. CT2Rep: Automated Radiology Report Generation for 3D Medical Imaging. https://arxiv.org/abs/2403.06801
- Hamamci et al. 2024b. Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography. https://arxiv.org/abs/2403.17834
- Holtzman et al. 2019. The Curious Case of Neural Text Degeneration. https://arxiv.org/abs/1904.09751
- Huang et al. 2023. OPERA: Alleviating Hallucination in Multi-Modal Large Language Models via Over-Trust Penalty and Retrospection-Allocation. https://arxiv.org/abs/2311.17911
- Irvin et al. 2019. CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison. https://arxiv.org/abs/1901.07031
- Kadavath et al. 2022. Language Models (Mostly) Know What They Know. https://arxiv.org/abs/2207.05221
- Kim and Rush 2016. Sequence-Level Knowledge Distillation. https://arxiv.org/abs/1606.07947
- Kuhn et al. 2023. Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation. https://arxiv.org/abs/2302.09664
- Leng et al. 2023. Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding. https://arxiv.org/abs/2311.16922
- Li et al. 2015. A Diversity-Promoting Objective Function for Neural Conversation Models. https://arxiv.org/abs/1510.03055
- Li et al. 2022b. Contrastive Decoding: Open-ended Text Generation as Optimization. https://arxiv.org/abs/2210.15097
- Li et al. 2023b. Evaluating Object Hallucination in Large Vision-Language Models. https://arxiv.org/abs/2305.10355
- Liang et al. 2026a. Beyond the Embedding Bottleneck: Adaptive Retrieval-Augmented 3D CT Report Generation. https://arxiv.org/abs/2603.15822
- Liang et al. 2026d. SelfCue: Making a 3D CT Report Generator Say What It Already Knows. https://arxiv.org/abs/2609.31788
- Liang et al. 2026e. Learning a Rule Bank to Revise 3D CT Reports with Independent Evidence. https://arxiv.org/abs/2611.28281
- Lin et al. 2017. Focal Loss for Dense Object Detection. https://arxiv.org/abs/1708.02002
- Lin et al. 2022. Teaching Models to Express Their Uncertainty in Words. https://arxiv.org/abs/2205.14334
- Liu et al. 2026b. ORGANIC3D: Grounding 3D CT Vision Language Models in Organ Level Image Text Coupling. https://arxiv.org/abs/2611.23529
- Maye-Lasserre et al. 2026. Generating Reports or Repeating Templates? Measuring and Mitigating Template Collapse in 3D CT Report Generation. https://arxiv.org/abs/2605.30984
- Ostmeier et al. 2024. GREEN: Generative Radiology Report Evaluation and Error Notation. https://arxiv.org/abs/2405.03595
- Peng et al. 2017. NegBio: a high-performance tool for negation and uncertainty detection in radiology reports. https://arxiv.org/abs/1712.05898
- Piazza et al. 2024. CT-AGRG: Automated Abnormality-Guided Report Generation from 3D Chest CT Volumes. https://arxiv.org/abs/2408.11965
- Rohrbach et al. 2018. Object Hallucination in Image Captioning. https://arxiv.org/abs/1809.02156
- Sanchez et al. 2023. Stay on topic with Classifier-Free Guidance. https://arxiv.org/abs/2306.17806
- Shi et al. 2023. Trusting Your Evidence: Hallucinate Less with Context-aware Decoding. https://arxiv.org/abs/2305.14739
- Shukla et al. 2026 (MLMI). A Unified 3D Vision-Language Framework for Structured Multi-Study Volumetric Report Generation. https://papers.miccai.org/miccai-2026-sat/paper/MLMI_016.pdf
- Wang et al. 2026a. Enhancing Fine-Grained Spatial Grounding in 3D CT Report Generation via Discriminative Guidance. https://arxiv.org/abs/2604.10437
- Xin et al. 2025. Med3DVLM: An Efficient Vision-Language Model for 3D Medical Image Analysis. https://arxiv.org/abs/2503.20047
