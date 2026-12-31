# Training with Rewards and Preferences

Source: https://xserban.github.io/folia/ct-vlm/posts/p4-2-rl/ · Version 0.25 (2026-12-28) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Bumgardner et al. 2026, III-C Four-Phase Curriculum Learning, ‘III-C 3 Phase 3: Generative Fine-Tuning’], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a report generator is trained further with a score of its own reports, or with pairs of a better and a worse report. It also asks whether such a stage gives more than longer supervised training. The lecture assumes Lecture 1.3 on the scores, Lecture 3.3 on the errors of reports, and Lecture 4.1 on training in stages.*

## Introduction

A report generator is first trained with supervised fine-tuning. It receives a scan and the beginning of the report that a radiologist wrote, and it learns to give the next word of this report a high probability. This teaches the language of reports quickly. It does not say which words matter. A wrong finding may consist of a few words among hundreds, and the loss counts them like all others.

Training with rewards starts from the finished reports. The model writes a report by itself, a program compares it with the reference and gives it a number, the reward, and the weights are changed so that reports with a higher number become more probable. In training with preferences the program is replaced by pairs: for each scan there is a better and a worse report, and the model learns to prefer the better one. Several systems for chest CT were trained in one of these ways after their supervised training, among them NV-Reason-CT, Astra, and FORA (Myronenko et al. 2026) (Wang et al. 2026b) (Er et al. 2026).

Both methods promise to train what is wanted, and both train only what is measured. Three questions follow.

- How does a number for a whole report change the probabilities of its words?
- Which errors does a reward see, and which can a model make without losing anything?
- Is the additional stage the reason for better reports, or would longer supervised training have given the same?

**Running example.** The constructed scan of this series shows a nodule of 6 mm in the right lower lobe, a small pleural effusion on the left, calcium in the coronary arteries, and a small pericardial effusion. A model writes four different reports for it. One names all four findings, one replaces the pericardial effusion by an emphysema that is not there, one is short and names two findings, and one calls the chest normal. A reward gives each report a number. Which of the four does the update push towards a higher probability, and how strongly?

**Outline.** The background compares the loss of supervised training with a reward and introduces the words policy, sample, and reward. §1 follows the four reports from their rewards to the update. This is the main calculation. §2 asks which errors a reward sees, and §3 explains training on pairs. §4 shows how a reward can rise while the reports do not improve, and §5 how a training is kept stable. §6 compares seven studies on CT volumes, and two on single images, with regard to the gain over supervised training and ends with a decision for the constructed hospital. The scores themselves are treated in Lectures 1.3 and 4.4, and the computers for such a training in Lecture 4.5.

**To remember.** Before you compare methods, write down which errors of your model you want to remove. The reward or the pairs have to contain these errors and their opposites, for example false findings beside omissions, and §2 and §3 can be read with this list in hand.

## Background

**In short.** Supervised training raises the probability of the next word of a given report. Training with rewards scores whole reports that the model has written itself. A language model in such a training is called a policy, each report that it draws is a sample, and the reward is the number that a program assigns to it. Because the reward is only a number, any score can be used, including one that measures the wrong thing.

### What the supervised loss counts

*Supervised fine-tuning* (SFT) shows the model the reference report and asks at each position for the probability of the word that stands there. The loss is averaged over all words, so that every word counts equally. For a report this has two consequences.

First, most of the words are normal. For the reports of CT-RATE, one group of authors estimates that nine tokens out of ten describe normal anatomy [Bumgardner et al. 2026, III-C Four-Phase Curriculum Learning, ‘III-C 3 Phase 3: Generative Fine-Tuning’]. In their view a model can reach a low loss with fluent normal sentences and learn to ignore the image. The sentence on the pericardial effusion has about five tokens in a report of 250, which are 2% of the terms that are averaged . Whether it says “small” or “no” is a matter of a single word.

> **Calculation.** Share of one sentence in the terms of the loss: “Small pericardial effusion.”: about 5 of 250 tokens; 5 ÷ 250 = 2%

Second, the model never sees its own reports during this training. At each position it receives the correct beginning of the report. When it is used, it has to continue what it wrote itself, including its errors.

Supervised training can be adapted to the first point without any reward. Rare findings can be given more weight in the loss (see Lecture 3.3 §6), or normal sentences can be removed (see Lecture 4.1 §2). The comparison in §6 returns to this possibility.

**To remember.** A low supervised loss means that a report sounds like the reference. Before you add another stage, check with a score for findings whether the content is right as well.

### Policy, sample, and reward

A language model gives each possible next word a probability. If words are drawn according to these probabilities, the same scan leads to a different report each time. This is called sampling, and each report is a *sample*. At a temperature of 1 the probabilities are used as they are, and at lower values the more probable words are favoured. In this field the model that writes the samples is called the policy, and we write it $\pi_\theta$, where $\theta$ are its weights. (The letter without an index stands for the frequency of a finding in other lectures.)

The reward $R$ is a number for a finished report. It can come from a rule, such as an F1 over findings, from another trained model, or from a person. It does not need a derivative, because the update uses the number only as a weight. The training that uses it is called reinforcement learning (RL). The idea is older than large language models. In 2016 it was used to train descriptions of photographs directly on the score by which they were judged [Rennie et al. 2016, Abstract], and in 2020 for reports on chest radiographs, with rewards for entities that agree with the reference [Miura et al. 2020, Abstract].

**To remember.** A reward can be anything that returns a number. This freedom is the strength of the method and the source of its typical failure, so begin with the reward when you judge such a study.

### Scores in this lecture

The F1 of a finding lies between 0 and 1 and combines precision and recall (see Lecture 1.3, background). For reports, a program first reads from the text which findings it states. For the 18 findings of CT-RATE this is usually RadBERT. The *macro F1* is the mean over the findings, so that rare findings count as much as frequent ones. The *micro F1* counts all statements together, so that frequent findings dominate. The two must not be compared with each other.

GREEN asks a language model to list matched findings and serious errors in a report. Its value is the number of matches divided by the sum of matches and errors. RadGraph F1 compares medical terms and their relations, RaTEScore compares medical terms by their meaning, and BLEU and ROUGE compare the wording. Several of these were made for chest radiographs, and Lecture 4.4 examines how well they work for CT.

All of them can serve in two roles, as a reward during the training or as a test afterwards. If the same score has both roles, its gain shows that the training worked as an optimisation. For a report, it does not show that the whole is better, because the score covers only a part of it. For a closed question the right answer is itself the aim, and a gain on new questions is a real one.

**To remember.** Write down for each score in a study whether it was also the reward. A gain in another score, measured on other cases, is the stronger result.

## 1. From sampled reports to updates

**In short.** The model writes several reports for the same scan. Their average reward is the reference point: a report above it is pushed towards a higher probability, and one below it towards a lower one. A good report among better ones is therefore pushed down. The update credits the whole report, with its right and its wrong sentences alike.

### A group of four reports

A reward of 1.5 says little by itself. The scan may be easy, so that every report reaches 2, or difficult, so that 1.5 is excellent. The update therefore needs a reference point for each scan. The method used in most of the CT studies below takes it from the model itself. It draws a group of reports for the same scan and uses their average reward as the reference [Shao et al. 2024, Section 4.1 Group Relative Policy Optimization, ‘4.1.1 From PPO to GRPO’]. The method is called group relative policy optimisation (GRPO) and was introduced for mathematical problems (Shao et al. 2024).

For our example we take the reward of NV-Reason-CT, which is published in full (Myronenko et al. 2026). The model writes a report and then a list of findings in a marked block. The reward $R$ has three parts [Myronenko et al. 2026, Section 3.8 Region-aware verifiable rewards].

- **Findings.** Twice the F1 between the list and the findings of the reference. With $n$ findings in the list, $m$ in the reference, and $k$ in both, the F1 is $2k/(n+m)$.
- **Form.** Up to one half. The full value needs all headings in the right order, text below them, and an impression as a numbered or bulleted list [Myronenko et al. 2026, Section 3.8 Region-aware verifiable rewards, ‘Structured-report reward’].
- **Length.** Zero between 180 and 900 tokens [Myronenko et al. 2026, Section 3.8 Region-aware verifiable rewards, ‘Length-band penalty’]. A shorter or longer text loses up to 1. The whole answer of the model is counted, with its written reasoning and the list. In our example we leave out the reasoning.

**Four reports for the constructed scan.** The reference contains four findings. All four reports have the complete form, and three of them have 250 tokens, so that their length costs nothing. The third has 135 tokens and loses 0.25.

| Report | Findings in its list                                                  | Findings part | Form and length | Reward |
|:-------|:----------------------------------------------------------------------|--------------:|----------------:|-------:|
| A      | all four                                                              |          2.00 |            0.50 |   2.50 |
| B      | nodule, pleural effusion, calcium, and an emphysema that is not there |          1.50 |            0.50 |   2.00 |
| C      | pleural effusion and calcium, short                                   |          1.33 |            0.25 |   1.58 |
| D      | no finding                                                            |          0.00 |            0.50 |   0.50 |

Each reward is the sum of its parts, for A , B , C , and D .

> **Calculation.** Reward of report A: Findings: 2 × 4 ÷ (4 + 4) = 1; 2 × 1 + 0.5 × 1 + 0 = 2.5

> **Calculation.** Reward of report B: Findings: 2 × 3 ÷ (4 + 4) = 0.75; 2 × 0.75 + 0.5 × 1 + 0 = 2.0

> **Calculation.** Reward of report C: Findings: 2 × 2 ÷ (2 + 4) = 0.667; Length: (135 − 180) ÷ 180 = −0.25; 2 × 0.667 + 0.5 × 1 − 0.25 = 1.58

> **Calculation.** Reward of report D: Findings: no entry in common, 0; 2 × 0 + 0.5 × 1 + 0 = 0.5

The average is 1.65 . The distance of each report from it is divided by the standard deviation, so that the size of the update does not depend on the unit of the reward. The standard deviation of the four rewards is 0.74 . The result is the advantage.

> **Calculation.** Average of the group: (2.5 + 2.0 + 1.583 + 0.5) ÷ 4 = 1.646

> **Calculation.** Standard deviation of the group: Squared distances from the average: 0.730, 0.125, 0.004, 1.313; Their mean: 0.543. Square root: 0.737

- A has an advantage of 1.16. It is pushed up strongly.
- B has 0.48 and is pushed up too, although it contains a finding that does not exist.
- C has −0.08 and is pushed down slightly, although both of its findings are correct [Calculation: Advantages: A: (2.500 − 1.646) ÷ 0.737 = 1.16; B: (2.000 − 1.646) ÷ 0.737 = 0.48; C: (1.583 − 1.646) ÷ 0.737 = −0.08; D: (0.500 − 1.646) ÷ 0.737 = −1.56].
- D has −1.56 and is pushed down most.

Written as a formula, the advantage of report $i$ in a group of $G$ reports is

$$
A_i = \frac{R_i - \bar{R}}{s + \varepsilon},
$$

where $\bar{R}$ is the average of the group and $s$ the standard deviation. The small constant $\varepsilon$ prevents a division by zero, and we set it to zero here.

The calculation contains assumptions, and other choices change its numbers. We divide by the standard deviation of the same four rewards and use $G$ in its denominator. Many programs use $G - 1$. The advantages are then 1.00, 0.42, −0.07, and −1.35 . NV-Reason-CT itself subtracts the average of the group but divides by the standard deviation of all rewards that are processed together [Myronenko et al. 2026, Section 3.7 Group Relative Policy Optimization], for which our single scan gives no value. In all these forms the signs and the order stay the same. We also assume that calcium, emphysema, and both effusions belong to the 30 findings of the chest that the reward knows. The text that we hold does not print this list.

> **Calculation.** Advantages with G − 1 in the standard deviation: Square root of 2.172 ÷ 3 = 0.851; A 1.00, B 0.42, C −0.07, D −1.35

**Figure 1.** A report is pushed by its distance from the average of its group. Left: the rewards of the four reports, with their average as a dashed line. Right: the resulting advantages, upwards for a push to a higher probability and downwards for a push to a lower one. *Try:* choose the group in which C stands beside three reports like D. C rises although its own reward has not changed. *Simplified:* one scan, four reports, and the standard deviation of these four with $G$ in the denominator.

The reference point depends on the company of a report. If the other three reports had all called the chest normal, the same report C would have an advantage of 1.73 . If all four rewards are equal, every advantage is zero, and the reward gives no signal for this scan. Its reports can still change through a penalty (§5) and through the updates for other scans, because all share the same weights. All rewards are equal when a scan is too easy or too difficult, or when the model always writes the same report. A model with template collapse (see Lecture 3.3 §2) therefore gives this method nothing to compare.

> **Calculation.** Report C beside three reports like D: Average: (1.583 + 3 × 0.5) ÷ 4 = 0.771, standard deviation 0.469; C: (1.583 − 0.771) ÷ 0.469 = 1.73

**To remember.** To predict an update, calculate the average of the group first and look at the signs. Scans on which all samples receive the same reward contribute no signal from the reward, so count how many of these a training contains.

### What an update changes

The probability of a report is the product of the probabilities of its tokens. A positive advantage pushes the probability of each token of the report upwards, given the tokens before it, and a negative one pushes it downwards. Every token receives the same advantage. The push is no guarantee. All tokens and reports share the same weights, and the pushes of the others can outweigh it. If, for example, report A already has a probability of 60% and B one of 10%, A can gain so much that B becomes less probable in spite of its positive advantage . Report B is rewarded as a whole, and the sentence on the emphysema is pushed up with the three correct ones. Only the comparison over many scans corrects this. If reports with a false emphysema usually score lower than their siblings, the sentence loses in the sum.

> **Calculation.** Report B beside a very probable report A: Assumed: each report is one option of a softmax, with probabilities A 0.6, B, C, and D 0.1 each, and 0.1 for all others; Push on each score, advantage ÷ 4: A 0.29, B 0.12, C −0.02, D −0.39; Mean push, weighted by probability: 0.6 × 0.29 + 0.1 × (0.12 − 0.02 − 0.39) = 0.145; Relative change of B, for a small step: 0.12 − 0.145 = −0.025, so B falls

This has three practical consequences.

- **Many samples are needed.** The reward says that a report is good and not which sentence made it good. NV-Reason-CT draws 16 reports for each scan [Myronenko et al. 2026, Section 3.9 Training and implementation details], and Astra 8 [Wang et al. 2026b, Section 4.5 Implementation details, ‘4.5.1 Training settings’].
- **Nothing is learned that is never sampled.** If the model never writes “pericardial effusion” for any scan, no reward can push the phrase upwards directly. The supervised stage has to supply it first. In a study on the outlining of organs and tumours in CT, here of the abdomen, training with rewards alone did not converge [Wang et al. 2026i, Section 3.4 Ablation Study]. Where the model only chooses among given answers, the right one is sampled now and then even without this stage, and training with rewards alone can succeed (§6).
- **Each step must stay small.** The samples were written by the old weights. After several updates they no longer represent the model. GRPO takes over a limit from an earlier method, proximal policy optimisation. Once the probability of a token has changed by a set factor, for instance by 20%, a further change in the same direction brings no advantage.

**To remember.** Before a reward stage, sample 16 reports for each validation scan and count, for each finding, in how many of the scans that have it the finding appears at least once. A finding that appears in none of them needs more supervised training, not a reward. A single scan is not enough: a finding written in 5% of the samples is absent from all 16 with a probability of 44%.

Proximal policy optimisation and later variants

Proximal policy optimisation (PPO) is the method from which GRPO was derived (Schulman et al. 2017). It takes the reference point from a second network that predicts the expected reward at every token. According to the authors of GRPO, this network is about as large as the model itself [Shao et al. 2024, Section 4.1 Group Relative Policy Optimization, ‘4.1.1 From PPO to GRPO’]. GRPO replaces it by the average of the group and thereby saves its memory. The CT studies with rewards in §6 name GRPO as their method.

Two later proposals concern the division in GRPO. The authors of *Dr. GRPO* point out that a scan or question on which all rewards are nearly equal has a small standard deviation and therefore receives a large weight [Liu et al. 2025a, Section 3.1 GRPO Leads to Biased Optimization]. They leave out this division, and the one by the length of the text [Liu et al. 2025a, Figure 1]. The second one makes each token of a short report count more than one of a long report. The authors of *DAPO* give every token the same weight and set a higher upper limit, so that the samples keep their variety [Yu et al. 2025, Section 1 Introduction]. NV-Reason-CT uses such unequal limits of 0.20 and 0.28 [Myronenko et al. 2026, Section 3.7 Group Relative Policy Optimization].

**To remember.** Two trainings called GRPO can differ in their divisions. If you repeat a published training, look up over which rewards the standard deviation is taken and whether the length of the report enters.

#### The update as a formula (research level)

Let $x$ be the scan with the request and $y_i$ the sampled report $i$ with tokens $y_{i,t}$. Let $\rho_{i,t}$ be the probability of a token under the present weights divided by that under the weights that wrote the sample. The loss that NV-Reason-CT minimises is

$$
\mathcal{L} = -\,\mathrm{mean}_{i,t}\Big[\min\big(\rho_{i,t}A_i,\ \mathrm{clip}(\rho_{i,t},\,1-\varepsilon_{\text{low}},\,1+\varepsilon_{\text{high}})\,A_i\big)\Big].
$$

At the first step all $\rho$ equal 1, and the gradient is that of the ordinary supervised loss on the sampled reports, with each report weighted by its advantage. For a report with a positive advantage the update is thus the same as in supervised training on the model’s own report. For a negative advantage its sign is reversed. The minimum and the clip have an effect only later. If $A_i$ is positive and $\rho$ exceeds $1+\varepsilon_{\text{high}}$, the term is constant, and its gradient is zero. The clip removes the incentive for a larger change. It does not forbid one, because the weights are shared, and other tokens can still move the probability further.

**To remember.** You can test a program for this loss at its first step. With all advantages set to 1, its gradient must equal that of supervised training on the sampled reports.

## 2. What a reward sees

**In short.** Each kind of reward notices some errors and is blind to others. A list of findings does not contain the side of a nodule. A comparison of words does not notice how serious an error is. What the reward does not see, the training has no reason to correct, and the model may even get worse there. A reward on the answer also leaves open whether a written chain of reasoning has any influence on it.

### Demands on a reward

A useful reward has to meet three demands, and they pull in different directions.

- **It can be calculated often.** Every sampled report is scored. The comparison of two lists of findings costs almost nothing, whereas a judging language model has to read both reports each time.
- **It distinguishes the samples of one group.** A rule that gives almost every report the same value produces no advantages. A score with many steps, such as the number of correct attributes, gives a signal more often than a plain right or wrong. The authors of Astra report that such dense rewards worked better than sparse ones [Wang et al. 2026b, Section 2.8 Reinforcement Learning enhances fine-grained caption ability] in their comparison. We hold only the caption of the table with the values.
- **It agrees with the purpose.** The purpose is a report that is right and useful. No formula contains this completely.

Whether a reward meets the third demand cannot be read from its formula with certainty. It can be tested by adding one error at a time to a correct report.

**To remember.** Build a small set of reports with one known error each, and calculate the reward for all of them before the training. If an error does not change the reward, the training has no reason to remove it.

### One reward and six changes

**The reward of NV-Reason-CT on changed versions of report A.** The complete report has 2.50.

| Change to report A                                                       | Reward | Difference |
|:-------------------------------------------------------------------------|-------:|-----------:|
| The pericardial effusion is missing                                      |   2.21 |      −0.29 |
| The pericardial effusion is denied in the text and missing in the list   |   2.21 |      −0.29 |
| An emphysema is added that is not there                                  |   2.28 |      −0.22 |
| The nodule is placed in the left lower lobe                              |   2.50 |          0 |
| The text denies the pericardial effusion, and the list still contains it |   2.50 |          0 |
| Five correct normal sentences are added, within the limit of the length  |   2.50 |          0 |

Only the F1 over the list changes. The missing finding costs 0.29 , and the false one 0.22 .

> **Calculation.** Report A without the pericardial effusion: Findings: 2 × 3 ÷ (3 + 4) = 0.857; 2 × 0.857 + 0.5 = 2.21, lower by 0.29

> **Calculation.** Report A with an emphysema that is not there: Findings: 2 × 4 ÷ (5 + 4) = 0.889; 2 × 0.889 + 0.5 = 2.28, lower by 0.22

The reward sees omissions and false findings and gives them similar weight. It treats a denied finding like a missing one. It does not see the wrong side, nor a contradiction between text and list, because it reads only the list in the marked block [Myronenko et al. 2026, Section 3.8 Region-aware verifiable rewards, ‘Abnormality-set correctness’]. The part for the form checks headings and order, and the authors state that it says nothing about the correctness of the text [Myronenko et al. 2026, Section 3.8 Region-aware verifiable rewards, ‘Structured-report reward’]. This need not make the reports of the system bad. It means that the correctness of its sentences rests on the supervised training and on whatever the text takes over from the list.

An advantage of the same reward stands in the last row. Once an answer has 180 tokens, normal sentences bring nothing, so the model has no reason to add them (§4).

**Figure 2.** The reward reacts to some errors and not to others. The bars show the parts of the reward for one report on the constructed scan. At first the pericardial effusion is missing and the nodule is on the wrong side. *Try:* switch off each of the two errors, and then add the others. *Simplified:* the published reward of NV-Reason-CT, applied to a constructed report with complete form.

**To remember.** If a reward reads a separate list, compare list and text in the finished reports. Agreement between them is then a separate score, because the training did not ask for it.

### Four kinds of rewards

| Kind                                   | Example in training                                                                                                                                     | Sees by its construction                                   | Does not see                                                                             |
|:---------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------|:-----------------------------------------------------------------------------------------|
| Agreement of findings                  | NV-Reason-CT, a list of 30 findings                                                                                                                     | omitted and false findings on the list                     | side, size, place, findings outside the list                                             |
| Attributes for each region of the body | Astra, the score FORTE with degree, place, features, and impression [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.3 Training strategy’] | words for size, place, and kind that are in its dictionary | terms outside the dictionary, and which term belongs to which finding in the same region |
| Overlap of words                       | ACTOR, one part of its reward for free answers                                                                                                          | missing passages of the reference                          | how serious an error is, since “no” is a single word                                     |
| Judgement of a language model          | RadAgent, one of several parts                                                                                                                          | errors that need an understanding of the text              | its own mistakes and preferences (§4)                                                    |

The entries in the last two columns follow from the definitions and are our reading. Details matter as much as the kind. The original version of FORTE paired sentences of the two reports, so that a cyst of the liver could be compared with one of the kidney [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.3 Training strategy’]. The authors of Astra limited each comparison to one region and extended the dictionary. According to them, the original dictionary did not give comparable gains [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.3 Training strategy’].

Rewards are usually combined, and their weights decide which error is cheap. An F1 in the reward also moves the point at which a model mentions an uncertain finding. For the highest F1 it has to mention findings that it considers less probable than one half (see Lecture 3.3 §3). A gain in F1 after such a training can therefore have two causes: better recognition, or the same recognition with a lower threshold.

**Denied findings.** The error that Lecture 3.3 §5 calls a false negation deserves a separate look. In reports by five systems, a falsely denied finding went together with a GREEN that was higher by 0.010 than silence, with an interval from 0.002 to 0.020 [Li et al. 2026b, Appendix D Evaluation Details, ‘Metric regression’]. Over 14 systems the interval included zero [Li et al. 2026b, Table 14]. To state the present finding correctly brought no more in the five systems, namely 0.005, with an interval from 0.001 to 0.008 [Li et al. 2026b, Table 14]. A correct negative sentence came with a gain of 0.025 [Li et al. 2026b, Table 14]. If GREEN were a reward, a model unsure about a finding would on this evidence lose nothing by denying it, and it would gain whenever the denial is right. We infer this from an analysis of finished reports. The study trained no model with GREEN. Its authors add one observation: a setting of its planner chosen by GREEN would have favoured false negations [Li et al. 2026b, Appendix E Additional Results, ‘Plans as λ lambda and κ kappa vary’].

**To remember.** Choose the scores for the test of a training by what its reward leaves out. For CT reports these are often the side, denied findings, and contradictions within the report, each counted before and after.

### Rewards and written reasoning

Some models write a chain of thought before the answer (see Lecture 3.1 §5). Such behaviour is trained in two steps. In the supervised step the model receives examples of reasoning. For NV-Reason-CT, radiologists were recorded while they read scans and spoke about their observations [Myronenko et al. 2026, Section 4.2 Data Curation], and a language model rewrote further reports in this style. In the second step the reward scores the answer. For DeepSeek-R1-Zero, a general model, the rewards mainly checked the right answer and the form [DeepSeek-AI et al. 2025, Section 2.2 Reward Design]. NV-Reason-CT is similar. No part of its reward judges the content of the chain.

A chain is therefore trained only through its effect on the answer, and the effect may be absent. It can be tested by changing the chain. The following procedure is ours, and we know of no CT study among the held papers, which are the publications collected for this series, that reports it (see §8 on the search).

1.  Let the model write chain and answer for each scan.
2.  Keep the scan, replace the chain by an empty one, by one cut off in the middle, or by the chain for another patient’s scan, and let the model write the answer again.
3.  Compare the answers. The foreign chain has to name other findings than the patient’s own. If the answers then stay the same, they do not follow the chain. If they follow the foreign chain, the model reads its chain, and an error in it will reach the answer.

A related test adds a hint to the request and asks whether the system admits its influence. RadAgent was tested in this way on CT reports (see Lecture 4.3 §3). The test comes from a study on text. Questions with several options were asked twice, the second time with a hint to one option. Where the hint had changed the answer, the authors looked for a mention of it in the chain. Two reasoning models mentioned it in 25% and 39% [Chen et al. 2025a, Section 3 Benchmarking CoT Faithfulness of Reasoning Models, ‘CoTs of reasoning models of…] of the cases. For an earlier state of one of the two models, further training with rewards on the answer first raised this share, and then it levelled off [Chen et al. 2025a, Abstract]. Whether reasoning helps at all with CT is a separate question. The tests in Lecture 3.1 §5 showed no clear gain when a model answers from the image.

**To remember.** Test a chain by exchanging it, and do not judge it by its plausibility. A reward on the answer gives no reason to expect that the chain is true.

## 3. Preference pairs

**In short.** A pair consists of a better and a worse report for the same scan. The model is trained so that the better one gains probability relative to the worse one, compared with an older copy of itself. No reports have to be sampled and scored during the training. For CT, the pairs of FORA were made by adding errors to the reference reports, which is cheap. The model learns from the pairs what they contain, including unwanted regularities such as a greater length.

### The loss of a pair

Direct preference optimisation (DPO) uses a fixed copy of the model from the beginning of the stage, the *old model*. For each report of a pair it calculates how much the logarithm of its probability has changed since then. The loss falls when the change of the better report exceeds the change of the worse one (Rafailov et al. 2023). With $\Delta_{+}$ for the change of the better and $\Delta_{-}$ for that of the worse report it is

$$
\mathcal{L} = -\ln \sigma\big(\beta\,(\Delta_{+} - \Delta_{-})\big), \qquad \sigma(z) = \frac{1}{1+e^{-z}}.
$$

The number $\beta$ states how strongly the model is bound to its old version. A small value permits large changes before the loss is satisfied. FORA used 0.1 [Er et al. 2026, Section 4.6 Report generation].

**One pair for the constructed scan.** The better report names all four findings. The worse one is identical, except that the sentence on the pericardial effusion is missing. At the start the model equals its old copy, both changes are zero, and the loss is 0.69 . After some steps the logarithm of the probability has risen by 5 for the better report and fallen by 10 for the worse one. The loss is then 0.20, and the next step from this pair has only 18% of the full weight . The more clearly the model already orders a pair correctly, the less this pair changes it.

> **Calculation.** Loss of a pair at the start: Both changes are 0: −ln(0.5) = 0.69

> **Calculation.** Loss of a pair after some steps, β = 0.1: Difference of the changes: 5 − (−10) = 15; Share: 1 ÷ (1 + e^(−1.5)) = 0.82; Loss: −ln(0.82) = 0.20. Weight of the next step: 1 − 0.82 = 0.18

The loss contains only the difference. If the better report falls by 5 and the worse one by 20, the loss is 0.20 as well . A training can therefore improve its loss while the good report also becomes less probable. FORA adds a second term to the loss, the ordinary supervised loss on the better report [Er et al. 2026, Section 4.6 Report generation]. By our reading it counteracts this fall.

> **Calculation.** A pair in which both reports become less likely: Difference of the changes: −5 − (−20) = 15; Loss: 0.20, as before

**To remember.** Record the probability of the better reports during the training, and not the loss alone. If it falls, add a supervised term or reduce the learning rate.

### Sources of pairs

**Changed references.** FORA makes the worse report from the reference by adding an error. Its pool holds 1.6 million pairs from 290,033 reports, and about 72,000 pairs were used [Er et al. 2026, Section 4.6 Report generation]. The table shows the kinds of errors, with constructed examples for our scan.

| Error in the worse report | Example                                                                                |
|:--------------------------|:---------------------------------------------------------------------------------------|
| Findings left out         | The sentence on the pericardial effusion is missing.                                   |
| Finding added             | “Emphysema in both upper lobes.”                                                       |
| Abnormal made normal      | “The coronary arteries show no calcification.”                                         |
| Sentence repeated         | The sentence on the pleural effusion stands twice.                                     |
| Attribute changed         | “Small pleural effusion on the right.”                                                 |
| Denied finding asserted   | The reference says “No enlarged lymph nodes”, the worse report “Enlarged lymph nodes”. |

The errors can be chosen. A group that knows from Lecture 3.3 how its model fails can make pairs for exactly this failure. The side, which the reward in §2 did not see, is no difficulty here. Each pair also has a nearly certain order, because the error was put in deliberately. An exception is an added finding that is present and that the reference left out.

**Samples ranked by a score.** Several reports are sampled, a score ranks them, and the best forms a pair with another one. This was done for chest radiographs with scores as a replacement for the preferences of radiologists [Xiao et al. 2025, Section 3.1 Preference Datasets Construction]. Such pairs show the errors that the model really makes. They also inherit the blind spots of the score, as a reward does.

**Judgements of radiologists.** These are closest to the purpose and the most expensive. How well a score replaces them was tested by the makers of GREEN for their own score, on 100 pairs of reports for chest radiographs. Pairs on which the two radiologists disagreed were left out [Ostmeier et al. 2024 (GREEN), GREEN Summary]. In the others, GREEN preferred the same report in 62%, with an interval from 49 to 75% [Ostmeier et al. 2024 (GREEN), Section 5.2 OOD External Abdominal CT dataset]. Choosing at random would give 50%, and the interval contains this value. For CT reports we found no such test among the held papers.

**To remember.** With few means, begin with changed references. State the share of each kind of error in the pairs, because it is the actual design of the training.

### What pairs teach unintentionally

A model finds every regularity that separates better from worse reports. If the worse report always lacks a sentence, the better one is always longer, and “write more” satisfies the loss as well as “write what is visible”. FORA’s pairs contained added findings and repetitions too, which work against this. Even so, its reports named 7.1 findings after the training and 2.8 before [Er et al. 2026, Section 2.4 Concept-guided generation improves CT report completeness]. The reference has 9.6. The recall rose with the number of findings, whereas by our calculation in Lecture 3.3 §6 the precision fell from about 79% to 67%. Part of this is what was wanted, since the reports had been much too short. The numbers do not show how far the model learned to look better at the plan and how far it merely learned to write more.

A second danger lies in the edited sentences. An error made by a rule may be recognisable by its wording, for example because the repeated sentence is an exact copy. The model then learns to avoid the traces of the editing and not the error itself. The makers of FORA used, for their model for chest radiographs, a second round with changed versions of the model’s own reports [Er et al. 2026, Section 4.7 Chest radiograph model]. This brings the pairs closer to what the model writes. The effect of this round alone is not given in the held text.

**To remember.** Make as many pairs with an added error as with an omission, and compare the mean length of better and worse reports. Afterwards look at precision and recall together, never at the recall alone.

#### The origin of the loss (research level)

DPO was derived from the same aim as training with rewards. This aim is to maximise the mean reward minus $\beta$ times the distance from the old model (§5). For a given reward the best model under this aim is known. It multiplies the probability of each text under the old model by a factor that grows exponentially with the reward [Rafailov et al. 2023, Section 4 Direct Preference Optimization]. Solved for the reward, this gives $R = \beta\,\Delta$ plus a term that depends only on the scan. In the difference between two reports for the same scan this term cancels. If one further assumes that the probability of a preference is the logistic function of the difference between the rewards, the loss above follows.

The derivation shows where the method is limited. It holds for the best model and not for the path to it. The pairs also cover only those reports that someone wrote down, whereas sampled reports follow the model as it changes. Two later proposals change the assumption about preferences (Azar et al. 2023) or work with single reports marked as good or bad instead of pairs (Ethayarajh et al. 2024). We found no use of either in the held CT studies on reports.

**To remember.** Read $\beta\Delta$ as the reward that the model has assigned to a report. On validation pairs that were not used for training, it can be compared with the known order.

## 4. Exploited rewards

**In short.** A reward is a substitute for what one wants. A training finds the places where the substitute and the aim differ, and the reward then rises without better reports. Typical forms for reports are very short texts, many normal sentences, and strings of medical words. In one study, normal sentences that were added by a rule raised GREEN from 0.39 to 0.47 as a mean over chest, abdomen, and pelvis, but only from 0.26 to 0.29 for the chest. Such a gain is recognised by scores that were not the reward and by reading reports.

### Short reports

The clearest example comes from chest radiographs. The authors of RadVLM trained the same supervised model with different rewards and tested each result with all scores (Gundersen et al. 2025). The values are F1 and GREEN on a scale from 0 to 1.

| Reward                                   |                                                                                                        RadGraph F1 | GREEN | Mean length |
|:-----------------------------------------|-------------------------------------------------------------------------------------------------------------------:|------:|------------:|
| None, supervised model                   | 0.190 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.2 Reward choice influences report generation quality an…’] | 0.291 |         207 |
| RadGraph F1                              | 0.201 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.2 Reward choice influences report generation quality an…’] | 0.235 |          93 |
| RadCliQ, a combination of several scores | 0.258 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.2 Reward choice influences report generation quality an…’] | 0.327 |         171 |

With RadGraph F1 as the reward, this score rose a little, GREEN fell, and the reports became less than half as long. The authors see strong signs that the reward was exploited [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.2 Reward choice influences report generation quality an…’]. The formula explains this only in part. An F1 punishes every statement that is not in the reference, so statements with little chance of a match are better left out. It punishes omissions as well, so the shortest report is not the best one. Why the reports lost half of their length was not examined. The combined reward contains RadGraph F1 beside two other scores [Gundersen et al. 2025, Section 3.2 Model Training]. It raised RadGraph F1 more than the pure reward did. Two further rewards, BERTScore and GLEU, which compare meaning and wording, improved all scores as well [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.2 Reward choice influences report generation quality an…’], and the reports stayed about as long as before. RadGraph F1 was thus the exception among four rewards. The authors suspect that longer answers explain a part of the higher GREEN [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.2 Reward choice influences report generation quality an…’] with BERTScore and GLEU. By their table this can only mean longer than with RadCliQ, since the supervised model wrote reports of about the same length. The column of the length is headed “ANC”, and the held text explains neither the abbreviation nor the unit.

This is an instance of reward hacking: a reward rises through a difference between the reward and its purpose. The effect has been examined in general models, with a second reward model in the role of the human judges [Gao et al. 2022, Abstract]. If a model is trained on for long enough against an imperfect substitute, the quality by this judge can fall while the substitute rises [Gao et al. 2022, Abstract].

**To remember.** Report the length and the number of findings beside every score. If a gain comes with a large change of either, look for the cheapest report that would earn the same reward.

### Normal sentences

GREEN counts a matched normal sentence like a matched finding. The reference reports contain many normal sentences, so these are easy matches. A paper on the AMOS-MM data tested this without any training (Baharoon et al. 2025). For 400 cases, a rule searched each generated report for organs and conditions that it did not mention and added a standard normal sentence for each [Baharoon et al. 2025, ¶20]. The starting reports already contained findings added by a second model. Through the rule alone, the mean GREEN of chest, abdomen, and pelvis rose from 0.392 [Baharoon et al. 2025, t4] to 0.470 [Baharoon et al. 2025, t4]. Most of this rise came from the pelvis, where GREEN went from 0.526 to 0.708. The chest rose only from 0.260 to 0.287 (see Lecture 4.4 §4). No program had looked at the scan again for these sentences. RaTEScore hardly changed, from 0.599 to 0.601, and two of three scores for the wording fell [Baharoon et al. 2025, ¶34]. The authors suspect that the reports of the pelvis contain more normal findings [Baharoon et al. 2025, ¶34].

**The constructed scan with GREEN.** Suppose the reference contains the four findings and eight normal statements. A report names only the pleural effusion and two of the normal statements, all correctly. Three findings are missing. If each omission counts as a serious error, GREEN is 0.50 . If the model finds the pericardial effusion as well, GREEN rises to 0.67 . The same value is reached if it finds nothing further and adds three correct normal sentences, and with all eight normal statements it is 0.75 .

> **Calculation.** GREEN of a report with one of four findings: Matched: 1 finding and 2 normal statements. Errors: 3 omissions; 3 ÷ (3 + 3) = 0.50

> **Calculation.** GREEN with one further finding: Matched: 4. Errors: 2; 4 ÷ (4 + 2) = 0.67

> **Calculation.** GREEN with added normal sentences: Three more: 6 ÷ (6 + 3) = 0.67; All eight normal statements: 9 ÷ (9 + 3) = 0.75

**Figure 3.** Added normal sentences raise GREEN, as a further finding does. The line shows GREEN for a report on the constructed scan when correct normal sentences are added. The point at the left shows the report with one more finding and no added sentence. The dashed line is the F1 over the findings, which does not react. *Try:* change the number of findings that the report names. *Simplified:* our formula with one error for each omission, and not a judgement by the GREEN model.

The measurement itself belongs to Lecture 4.4. Its meaning for a training is an inference of ours. A model that is rewarded with GREEN can learn in a few steps what the rule did, because normal sentences are the most familiar part of its language. A radiologist would then receive a longer report with the same three omissions. For chest CT the measured gain was small, 0.027, and much smaller than in our constructed example. How strong this incentive would be for chest CT is therefore open.

**To remember.** For each reward, calculate what one found finding is worth and what one normal sentence is worth. If they are of similar size, the training will prefer the normal sentence, which is easier to produce.

### Signs in studies on CT

Several authors of CT systems describe such effects in their own trainings.

- **Astra.** With RaTEScore as the reward, the scores for the wording declined clearly. The authors suspect that the reward was exploited [Wang et al. 2026b, Section 2.8 Reinforcement Learning enhances fine-grained caption ability]. How large the decline was cannot be said from the held text (§2). The final reward is set to zero for a report with repetitions [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.3 Training strategy’].
- **RadAgent.** This agent calls tools before it writes a report. Without a part of the reward in which a language model judges whether it keeps to its checklist and whether its steps fit together, it no longer followed its checklist [Roschewitz et al. 2026, Report generation results, ‘Reward design’]. With this part from the first step, the quality of the reports suffered [Roschewitz et al. 2026, Report generation results, ‘Reward design’]. The authors therefore change the reward after 90 steps [Roschewitz et al. 2026, RL training of RadAgent, ‘Reward design’]. They also found that GREEN depended strongly on the length [Roschewitz et al. 2026, Evaluation metrics, ‘Report generation metrics’] of the reports.
- **NV-Reason-CT.** The reward contains a limit for the length against answers that consist of the list only and against very long reports [Myronenko et al. 2026, Section 3.8 Region-aware verifiable rewards, ‘Length-band penalty’]. The other parts alone would permit both (Myronenko et al. 2026).

For chest radiographs, one group rejected RadGraph F1 as a reward because strings of medical words without grammar could earn a high value [Guo et al. 2026a, Appendix 0.A Reward Selection and Analysis, ‘0.A.2 RadGraph F1’]. They used the overlap of words instead, although it says less about the content (Guo et al. 2026a).

**To remember.** Expect several rounds of reward design. Save sampled reports from every few steps, so that you can see when an unwanted habit began.

### Tests for an exploited reward

The following tests are our proposal and combine the observations above. None requires a radiologist for the first pass.

| Test                                                            | Sign of an exploited reward                                                                                                          |
|:----------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------|
| Scores that were not in the reward, on validation cases         | the reward rises, the others stay or fall                                                                                            |
| Mean length, number of findings, and number of normal sentences | one of them moves far from the value of the references                                                                               |
| Precision and recall for each finding                           | one rises at the cost of the other                                                                                                   |
| Denied findings and wrong sides, counted separately             | they increase, although the F1 rises                                                                                                 |
| Exchanged scan (see Lecture 1.3 §7)                             | the score with the wrong scan rises as much as the score with the right one. This also happens if the model only names more findings |
| A rule that adds normal sentences to the old reports            | the rule gains as much as the training                                                                                               |

The last test is the simplest and the most instructive. If a rule that never looks at the scan earns the same gain as the training, the gain does not show better reading of the scan.

After these tests, radiologists should compare reports from before and after the stage without knowing which is which. In the held papers on CT reports we found no such comparison for a reward or preference stage. The search covered the words for reader studies and preferences beside those for the methods.

**To remember.** Choose the scores for the final judgement before the training starts, and keep them out of the reward. Otherwise no independent measure is left at the end.

## 5. Stable training

**In short.** Training with rewards can end in short, repeated, or meaningless texts. A penalty on the distance from the old model holds the probabilities near their start. In one study on chest radiographs, the rewards fell towards zero without it. NV-Reason-CT was trained without such a penalty, so it is one brake among several. The others are a small learning rate, the limit on each update, a short stage, and the choice of an early state by validation.

### The penalty on the distance

Supervised training is pulled back to the reference reports at each step. Training with rewards has no such anchor. If an unusual text earns a high reward, its probability rises, more such texts are sampled, and the model moves away from the language of reports. Lecture 4.1 §4 describes penalties on changes of the weights. Here the penalty concerns the output. It compares the probabilities of the next word under the trained model with those under the old model, which is kept fixed. The measure is the Kullback-Leibler divergence (KL). It is zero if both models give all words the same probabilities, and it grows with the difference.

**The next word for the constructed scan.** After a sentence on the heart, suppose that the old model continues with “no” with probability 0.7, with “small” (for a small pericardial effusion) with 0.2, and with another word with 0.1. After some updates the values are 0.5, 0.4, and 0.1. The distance is 0.11 . If the training goes on until the values are 0.1, 0.8, and 0.1, it is 0.91 . All probabilities are assumed.

> **Calculation.** Distance of the new probabilities from the old ones: 0.5 × ln(0.5 ÷ 0.7) + 0.4 × ln(0.4 ÷ 0.2) + 0.1 × ln(1); = −0.168 + 0.277 + 0 = 0.11

> **Calculation.** The same after a larger change: 0.1 × ln(0.1 ÷ 0.7) + 0.8 × ln(0.8 ÷ 0.2) + 0.1 × ln(1); = −0.195 + 1.109 + 0 = 0.91

The distance is averaged over the words, multiplied by a number $\beta$, and subtracted from the aim. A small change costs little, and a large one becomes more and more expensive. The training therefore stops where a further gain in reward is no longer worth the distance. In the example, the move to “small” is the wanted one, and the penalty resists it like any other. A strong penalty thus also protects the old errors.

The published values of $\beta$ differ widely. They are 0.04 for the mathematical model with which GRPO was introduced, between 0.004 and 0.02 in four CT studies, and zero for NV-Reason-CT (table below). They cannot be compared directly, because the size of the rewards and of the advantages differs.

**To remember.** Record the distance from the old model during the training. A distance that rises quickly while the reward hardly improves is a reason to stop, whatever the value of the penalty.

### Evidence on the penalty

The held evidence for the effect of the penalty comes from chest radiographs. The authors of REVA-PO trained their own report generator with and without it (Guo et al. 2026a). Without it the reward fell towards zero early in the training [Guo et al. 2026a, Section 4.4 Ablation Study]. Both were scored afterwards on test cases. The F1 is that of 14 categories, read by the program CheXpert [Guo et al. 2026a, Section 4.1 Datasets and Metrics], and the paper does not say how it was averaged. With their full method it was 0.506 [Guo et al. 2026a, Table 4], with a constant penalty in place of their variable one 0.484 [Guo et al. 2026a, Table 4], and without a penalty 0.463 [Guo et al. 2026a, Table 4]. The training with a fixed old model collapsed after about 6,000 steps [Guo et al. 2026a, Section 4.4 Ablation Study]. The authors avoid this by replacing the old model at intervals by the state that is best on validation cases.

The authors conclude that the penalty is indispensable for reports on chest radiographs [Guo et al. 2026a, Section 4.4 Ablation Study]. It is not a general rule, since NV-Reason-CT was trained without a penalty of this kind [Myronenko et al. 2026, Section 3.7 Group Relative Policy Optimization]. Its paper reports no comparison with a penalty. It has a small learning rate, the clip, and a reward with a limit for the length. Which of these kept it stable is unknown.

**To remember.** Plan the penalty as a setting to be searched, with zero as one of the values. Whether you need it depends on the reward and on the length of the stage.

### Other causes and remedies

The penalty acts against one cause of instability only. The table lists others with their first signs.

| Observation                                 | Probable cause                                                       | Next step                                                                     |
|:--------------------------------------------|:---------------------------------------------------------------------|:------------------------------------------------------------------------------|
| All samples of a scan are nearly equal      | the variety of the samples is lost, or it was missing from the start | sample at temperature 1, reduce the learning rate, return to an earlier state |
| The reward does not rise at all             | too few samples differ in the reward                                 | choose scans of medium difficulty, use a reward with more steps               |
| Sentences are repeated                      | the reward does not punish repetition                                | reward of zero for repeated sentences, as in Astra                            |
| Reports end in the middle of a sentence     | they reached the largest permitted length                            | raise the limit, or give cut reports no positive reward                       |
| The reward rises and validation scores fall | the reward is exploited (§4)                                         | stop, keep the best state, change the reward                                  |

The advice in the last column is ours, except where a system is named. The second row has an example. ACTOR, a system that answers questions on CT with tools, kept for its reward stage only questions that the supervised model answered correctly in 25 to 62.5% of its attempts [Qian et al. 2026 (ACTOR), Section 3.2 Data Pipeline]. On these, the samples differ, and the group has something to compare. The selection also changes the training data, which matters in §6.

A model trained with samples at temperature 1 is usually used at a lower temperature or with the most probable word at each step. The validation has to be done with the setting of the later use.

**To remember.** Read ten sampled reports after every few steps. Repetitions, cut endings, and equal reports are often visible there before they appear in an average.

Published settings

The table shows what differs between the trainings, and it will date. The values belong to different rewards and models and do not form a recipe together.

| System                                          | Samples for each scan or question                                          | $\beta$                                                                                  | Learning rate                                                                     | Length of the stage |
|:------------------------------------------------|:---------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------|:--------------------|
| Astra (Wang et al. 2026b)                       | 8                                                                          | 0.004 [Wang et al. 2026b, Section 4.5 Implementation details, ‘4.5.1 Training settings’] | 0.000001                                                                          | 2 passes            |
| NV-Reason-CT (Myronenko et al. 2026)            | 16                                                                         | 0                                                                                        | 0.000001 [Myronenko et al. 2026, Section 3.9 Training and implementation details] | not found           |
| MedVol-R1 (Wang et al. 2026i)                   | 4                                                                          | 0.01 [Wang et al. 2026i, Section 3.1 Experimental Settings, ‘Implementation Details’]    | 0.000002                                                                          | 3 passes            |
| ACTOR (Qian et al. 2026 (ACTOR))                | 8 [Qian et al. 2026 (ACTOR), A.3 Training configuration]                   | 0.01                                                                                     | 0.000001                                                                          | 6 passes            |
| Agent of Rad-VL-JEPA (Wang et al. 2026d)        | 16                                                                         | 0.02 [Wang et al. 2026d, A.3 Query Policy, ‘Optimization’]                               | 0.000001                                                                          | 100 steps           |
| RadAgent (Roschewitz et al. 2026)               | 8 [Roschewitz et al. 2026, RL training of RadAgent, ‘Training pipeline’]   | not found                                                                                | 0.00001                                                                           | 150 steps           |
| DeepSeekMath, for comparison (Shao et al. 2024) | 64 [Shao et al. 2024, Section 4.2 Training and Evaluating DeepSeekMath-RL] | 0.04                                                                                     | 0.000001                                                                          | not compared        |

The supervised stages before had higher learning rates, namely 0.00003 [Wang et al. 2026b, Section 4.5 Implementation details, ‘4.5.1 Training settings’] in Astra, 0.00002 [Myronenko et al. 2026, Section 3.9 Training and implementation details] in NV-Reason-CT, 0.00002 [Wang et al. 2026i, Section 3.1 Experimental Settings, ‘Implementation Details’] in MedVol-R1, and 0.00001 [Qian et al. 2026 (ACTOR), B.1 API specification] in ACTOR.

**To remember.** In these four systems, the learning rate of the reward stage was 10 to 30 times lower than in the supervised stage before it. Begin low, and search upwards.

## 6. Gain over supervised training

**In short.** Seven held studies on CT volumes compare a model before and after a reward or preference stage, and all report a gain. None of them reports a supervised model that was trained further for as many steps on the same data. The gains therefore belong to the additional stage and are no proof of the value of the rewards. Two studies on questions about single images did train both ways on the same examples, and rewards were better there on CT images. In one of them, however, the rewarded model had more updates, in the other only the rewarded model was asked to reason in writing, and neither study tested reports. Two report generators without such a stage reached F1 values similar to those of a rewarded system. For a small hospital we recommend supervised training first, and then a comparison of pairs with an equally long supervised training.

### What a comparison has to hold equal

A reward stage changes several things at once. The model is trained for more steps. It often receives other data, for example selected scans or new questions. In the case of pairs it may also read the reference reports once more. Each of these can improve a model without any reward (see Lecture 4.1 §5).

The question “do rewards help?” therefore needs three trainings from the same supervised state:

1.  no further training,
2.  further supervised training on the same scans for as many steps, with its own search for the learning rate,
3.  the reward or preference stage.

The difference between 3 and 1 is the gain of the stage. Only the difference between 3 and 2 speaks for the rewards. “As many steps” is itself a choice, since a step with eight sampled reports processes more text than one with a single reference. Equal numbers of scans, and additionally equal computing time, would answer both readings.

**To remember.** Look in the table of a study for the row “supervised, trained for longer”. Check for this row whether the examples, the updates, or the computing time were equal, because each choice favours another side.

### Seven studies on CT volumes

The table lists the held studies on CT volumes that compare a model with and without such a stage. The columns follow the demands above. The column of the score also says whether the score was itself the reward.

| Study and task                                                         | Start of the stage                                                                                               | Compared                                                                                                                                | What else differed                                                                                                                                                                  | Score, and whether it was the reward                                                                                                                                                                                                                     | Before and after                                                                                                                                                                 | Trainings and test                                                                                                                |
|:-----------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------|
| FORA, reports from a plan of findings (Er et al. 2026)                 | supervised writer after its first stage, 4,666 steps [Er et al. 2026, Section 4.6 Report generation]             | 375 steps on pairs [Er et al. 2026, Section 4.11 Evaluation of report generation] against none                                          | more steps, a supervised term on the references. The plans were equal                                                                                                               | micro F1, findings with at least 10 cases. Not used in the training, which had pairs and no reward                                                                                                                                                       | 0.385 to 0.592 [Er et al. 2026, Section 2.4 Concept-guided generation improves CT report completeness], at a lower precision                                                     | one stated, 500 internal validation examinations                                                                                  |
| Astra, reports (Wang et al. 2026b)                                     | after 10 passes [Wang et al. 2026b, Section 4.5 Implementation details, ‘4.5.1 Training settings’]               | 2 passes with rewards against none                                                                                                      | more passes                                                                                                                                                                         | micro F1, 18 findings. Not the reward, which was FORTE                                                                                                                                                                                                   | 0.487 to 0.550 [Wang et al. 2026b, Table 1] on CT-RATE                                                                                                                           | one stated, 1,564 cases, intervals over cases                                                                                     |
| MedVol-R1, outlines of organs and tumours (Wang et al. 2026i)          | after 1 pass [Wang et al. 2026i, Section 3.1 Experimental Settings, ‘Implementation Details’]                    | 3 passes with rewards against none                                                                                                      | more passes                                                                                                                                                                         | Dice on AbdomenCT-1K, CT-ORG, and KiTS23, mostly of the abdomen. In part the reward, which contained the Dice of the slices around a chosen one [Wang et al. 2026i, Section 2.5 Stage II: Reward-Driven Policy Optimization via GRPO, ‘Reward Function’] | 0.855 to 0.899, 0.832 to 0.854, and 0.362 to 0.455 [Wang et al. 2026i, Table 1]                                                                                                  | one stated, no intervals                                                                                                          |
| ACTOR, questions on chest CT with tools (Qian et al. 2026 (ACTOR))     | after 2 passes [Qian et al. 2026 (ACTOR), A.3 Training configuration]                                            | 6 passes on selected questions against none                                                                                             | more passes, 12,011 selected questions                                                                                                                                              | share of right answers. This was the reward [Qian et al. 2026 (ACTOR), Section 4.2 Agentic Reinforcement Learning]                                                                                                                                       | 68.6 to 73.2% [Qian et al. 2026 (ACTOR), Section 5.2 Main Results] of the closed questions, higher by 4.6 percentage points [Qian et al. 2026 (ACTOR), Section 5.2 Main Results] | one stated, own test set, 4,214 closed questions [Qian et al. 2026 (ACTOR), Section 5.1 Setup]                                    |
| UniReason-Med, questions on images and CT volumes (Chen et al. 2026b)  | supervised model                                                                                                 | rewards on 40,000 further examples [Chen et al. 2026b, Section 4.2 Training Setup, ‘Stage 2: Reinforcement Learning (RL)’] against none | new data, half of them from the training part of the benchmark that is the test [Chen et al. 2026b, Section 4.2 Training Setup, ‘Stage 2: Reinforcement Learning (RL)’], more steps | mean share of right answers, volumes. This was the reward, beside a part for the format [Chen et al. 2026b, Section 3.3 Training Paradigm, ‘Stage 2: Grounded CoT RL with GRPO’]                                                                         | 70.2 to 83.8% [Chen et al. 2026b, Table 5]                                                                                                                                       | one stated                                                                                                                        |
| Rad-VL-JEPA, choice of questions to an image model (Wang et al. 2026d) | untrained language model with instructions [Wang et al. 2026d, A.3 Query Policy]                                 | 100 steps with rewards against none                                                                                                     | any training at all                                                                                                                                                                 | macro F1 of the findings, before the report is written. A relative of the reward, which counted corrected and spoiled statements [Wang et al. 2026d, Section 3.2 Reasoning Agent: Adaptive Query Selection, ‘Correction reward’]                         | 0.479 to 0.538 [Wang et al. 2026d, Table 5] with 0.6 billion weights, 0.548 to 0.554 [Wang et al. 2026d, Table 5] with 8 billion                                                 | one, validation cases used before [Wang et al. 2026d, C.2 Evidence Acquisition Across Query Model Sizes], intervals over patients |
| RadAgent, reports with tools (Roschewitz et al. 2026)                  | untrained agent with the same tools [Roschewitz et al. 2026, Report generation results, ‘Training-free results’] | 150 steps with rewards against none                                                                                                     | any training at all                                                                                                                                                                 | macro and micro F1. In part the reward, which contained an F1 over the same 18 findings [Roschewitz et al. 2026, RL training of RadAgent, ‘Reward design’]                                                                                               | higher, values only in a figure                                                                                                                                                  | one stated, internal and external                                                                                                 |

In every row the authors tested their own model. “One stated” means that the paper names no repetition. The kinds of score differ, so that the rows must not be compared with each other. Dice measures the overlap of two outlines, from 0 to 1.

**Was longer supervised training tested?** None of the papers mentions it. Rad-VL-JEPA and RadAgent start from a language model that had received no training for the task, so that no supervised model exists in their comparison. The other five compare the supervised model from which the stage started with the model after the stage. FORA says so explicitly, with one and the same state before and after [Er et al. 2026, Section 4.11 Evaluation of report generation]. If such a control was made and left out of the paper, we cannot know it. None of the seven names the missing control as a limit of its study.

**Was the score also the reward?** Only in FORA and Astra was the score itself not used in the training. It is still related to what was trained, since the pairs of FORA differ in omitted and added findings, and FORTE counts words that describe findings. In ACTOR and UniReason-Med the two were the same, apart from a part for the format in the second, and in the other three the score was a part or a close relative of the reward. By the rule of the background, the gains of these five show first of all that the optimisation worked. For the closed questions, more right answers on new questions are also a gain in themselves.

**FORA** shows the largest change of a report score. The recall rose from 25.5% to 53.1% and the F1 with it, whereas by our calculation in Lecture 3.3 §6 the precision fell from about 79% to 67%. Its conditions limit what follows from it. The tested training was a separate one. By our reading of the methods, it started after the first of two supervised stages, whereas the released writer had 1,750 further supervised steps and then 300 steps on pairs. The released writer was not built from the tested one [Er et al. 2026, Section 4.11 Evaluation of report generation]. The examinations come from a single hospital network [Er et al. 2026, Section 3 Discussion], and the findings were read by an automatic program, which according to the authors cannot replace a clinical review [Er et al. 2026, Section 3 Discussion]. The supervised writer had left out 72.1% of the findings in its plan, so there was much to gain. A writer with fewer omissions might gain less.

**Astra** gives the most detailed comparison for reports, with values for several data sets and intervals over the cases. Its two states differ by two passes over the data. The precision on CT-RATE rose from 56.1% to 57.9%, and the recall from 43.0% to 52.4% [Wang et al. 2026b, Table 1]. On two other chest collections, which had also supplied training data [Wang et al. 2026b, Section 2.2 CTRgDB lays the foundation for generalizable CT report generation], the F1 rose as well, from 0.293 to 0.349 [Wang et al. 2026b, Table 1] for BIMCV and from 0.450 to 0.474 [Wang et al. 2026b, Table 1] for INSPECT. On abdominal scans of Merlin, a further source of training data, it rose from 0.463 to 0.494. For INSPECT the precision hardly changed. For six collections that were not used in the training, the held text gives a larger gain, but only as a relative one. The micro F1 rose by 32% on average there, against 11% on the collections used in training [Wang et al. 2026b, Section 2.8 Reinforcement Learning enhances fine-grained caption ability]. A relative gain is large where the first value is small, and the table with the single values is held only as a caption. Not every report became better. By the authors’ analysis of CT-RATE, 39.6% of the cases gained clearly and 21.9% became worse [Wang et al. 2026b, Section 2.8 Reinforcement Learning enhances fine-grained caption ability]. The reports in this study had been rewritten in one form, and negative statements had been removed (see Lecture 4.1 §2).

The other rows concern outlines, questions, or the choice of tools. UniReason-Med contains one more informative comparison. Before any of its trainings, the model answered 57.3% of the questions on volumes correctly. Trained with rewards alone it reached 69.3%, and with supervised training alone 70.2% [Chen et al. 2026b, Table 5]. The two trainings used different examples. The large gain appeared only when the second training followed the first. Half of its new examples came from the training part of the benchmark on which the model was tested, whereas the supervised stage had used other examples. A supervised training on the new examples is missing, so that practice with this kind of question may explain a part of the gain.

Rad-VL-JEPA shows that the gain can depend on the starting point. For the smallest language model it was 0.059, with an interval from 0.049 to 0.068 [Wang et al. 2026d, Table 5], and for the three larger ones less than 0.01. For the largest it was 0.006, with an interval from 0.001 to 0.011 [Wang et al. 2026d, Table 5]. The comparison also contains the validity of the requests [Wang et al. 2026d, C.2 Evidence Acquisition Across Query Model Sizes], so a part of the gain may be that fewer of them failed.

**Questions about single images.** Two held studies trained the same model in both ways on the same examples. Their tasks are questions with given answers about single medical images, not volumes and not reports. Both begin with Qwen2-VL, a general model with 2 billion parameters.

MedVLM-R1 was trained with rewards on 600 questions about MRI. The supervised version received 600 questions about MRI as well, by our reading the same ones, with the same training setting [Pan et al. 2025a, Section 4 Experiments, ‘Baseline methods and evaluation metric’]. On MRI the two were almost equal, with 95.3 and 94.0% right answers. On 300 questions about CT images, a kind of image that this training did not contain, the unchanged model reached 50.7%, the supervised version 54.3% [Pan et al. 2025a, Table 1], and the rewarded one 70.3% [Pan et al. 2025a, Table 1]. The two were also given different instructions [Pan et al. 2025a, Section 4 Experiments, ‘Baseline methods and evaluation metric’], since only the rewarded one was asked to reason in writing.

In Med-R1, supervised training and training with rewards both lasted one pass over the data (Lai et al. 2025). The authors repeated each of them for eight kinds of medical images. Averaged over these eight trainings, one of which used CT images itself, the share of right answers on CT images was 66.3% with rewards and 51.7% with supervised training [Lai et al. 2025, IV-B Cross-Modality Generalization]. The passes were equal, but the updates were not. The supervised training made one update for 64 examples [Lai et al. 2025, III Method] and the other one for 4 [Lai et al. 2025, IV-A Setup]. By our calculation, the rewarded version thus had 16 times as many updates, so that longer training is not excluded as a reason for its gain.

These are the fairest comparisons that we hold, and they speak for rewards, in MedVLM-R1 above all where the kind of image changes between training and test. They do not decide the question for reports. The answer is a single letter, which a reward can check exactly, and the same check is the score. A report has many statements, and its reward sees only some of them (§2). In both studies the authors tested their own method, and neither paper states repeated trainings with other seeds.

**Without a comparison.** NV-Reason-CT was tested only after its reward stage. Its authors write that controlled trainings are needed [Myronenko et al. 2026, Section 6 Limitations] in order to separate the share of the rewards from that of the other new parts. MedGemma 1.5, which also reads CT, was trained with a reward stage, and we found no comparison for CT. The report on its predecessor says that rewards generalised better than supervised training for tasks with images [Sellergren et al. 2025, Section 2.2 Modeling Methodology, ‘Post-training’], without a number at this place. Two further systems for CT-RATE, AbSteering with pairs and one called “Mimicking Radiologists” with rewards, are known to us only through tables in other papers [Yu et al. 2026, Table 7] and are left out here. A group that builds a report generator for several examinations stopped after supervised training on purpose. It feared that training on preferences would make the probabilities of the model less reliable [Shukla et al. 2026 (MLMI), Section 2 Method].

**To remember.** Write “after an additional stage with rewards” where longer supervised training was not tested. The words “through rewards” need a comparison on the same data, and then the task belongs in the sentence as well, for example questions about single images.

### Supervised training alone

Two studies place models without a reward or preference stage beside NV-Reason-CT.

The authors of ULTRA tested released systems and their own under one protocol on all 3,039 validation volumes of CT-RATE (Yu et al. 2026). The macro F1 of NV-Reason-CT was 0.627, and that of Astra 0.487 [Yu et al. 2026, Table 8]. Their own supervised model reached 0.602 [Yu et al. 2026, Table 8]. The supervised model lies 0.025 below the best rewarded one and above the other. The two models have different strengths. NV-Reason-CT has the higher precision, 67% against 59%, and the lower recall, 59% against 62% [Yu et al. 2026, Table 8]. The 0.487 of Astra is a macro F1 on 3,039 volumes. It happens to equal its micro F1 before the reward stage in the table above, and the two have nothing to do with each other.

> **Calculation.** Difference between the two systems: 0.627 − 0.602 = 0.025

Lee and colleagues trained a model that decides on each finding before it writes (Lee et al. 2026). On 3,002 volumes it reached a macro F1 of 0.628, and the authors place it beside the published 0.592 of NV-Reason-CT. The difference depends on the value that is taken for NV-Reason-CT, because the held papers contain several. The table shows three of them, and Lecture 4.4 §3 discusses all.

| Volumes of CT-RATE                                                                         | NV-Reason-CT was run by | Macro F1 of NV-Reason-CT                                                                         | Supervised models on the same volumes                                                 |
|:-------------------------------------------------------------------------------------------|:------------------------|:-------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------|
| all 3,039                                                                                  | the authors of ULTRA    | 0.627                                                                                            | ULTRA 0.602, same test. Lee and colleagues 0.625 [Lee et al. 2026, Table 1], own test |
| 1,564, one for each scan                                                                   | the authors of ULTRA    | 0.623 [Yu et al. 2026, Table S17]                                                                | ULTRA 0.603 [Yu et al. 2026, Table S17], same test                                    |
| 3,002, without 37 that do not show the chest [Myronenko et al. 2026, Section 4.1 Datasets] | its makers              | 0.592 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘5.1.2 CT-RATE report generation’] | Lee and colleagues 0.628 [Lee et al. 2026, Table 1], own test                         |

The first and the last set of volumes are almost the same. We therefore consider the 37 volumes an unlikely reason for the difference between 0.627 and 0.592. The held texts do not explain it. The 0.628 of Lee and colleagues is higher than the published value by 0.036 and higher than the value from the test of ULTRA by 0.001.

No reward or preference stage was used for the model of Lee and colleagues. Only the 18 weights of its loss were estimated with a model that had been trained with a reward [Lee et al. 2026, Appendix A Implementation Settings, ‘Cost estimation’]. In the same study, a version was trained without these weights. A better threshold for each finding raised the macro F1 of its answers, not of its reports, from 0.508 to 0.610 [Lee et al. 2026, Section 4.3 Coupling finding decisions with positive-answer weighting] without any further training. With the weights the F1 of the answers rose only from 0.609 to 0.614. The authors write that much of what was missing in the answers without weights remained in their probabilities [Lee et al. 2026, Section 4.3 Coupling finding decisions with positive-answer weighting] (see Lecture 3.3 §4, also for an exception).

These systems differ in encoder, language model, and data. The numbers therefore do not show that rewards are useless, and NV-Reason-CT remained the best in the first of the two tests. They do show that a high F1 on CT-RATE can be reached without them. A weight on missed findings and a fitted threshold act on the same error as a reward for recall, and they are cheaper to try.

**To remember.** Before a reward stage, try the cheap means against omissions: weights on rare findings, a decision before the report, and, if the system gives a probability for each finding, fitted thresholds. The stage has to improve on this result and not on a plain supervised model.

### Decision for the constructed hospital

**2,200 reports for training and one GPU with 48 GB.** The hospital has followed Lecture 3.2 §6 and Lecture 4.1 §6. Its system starts from a model for public chest CT and was trained with LoRA of rank 16. On the 400 validation scans it now counts omissions, false findings, denied findings, and wrong sides. The following plan is our advice and was not tested in this form.

*Is there a reason for the stage?* If most omissions concern findings that the model never mentions, even in 16 samples of every scan that has them, a reward cannot help. Pairs contain the missing sentences, but so do the references, so the hospital first tries more supervised examples or a better encoder. If the findings appear in some samples and are missing in others, a stage can help.

*Pairs or rewards.* With two pairs for each scan, as in FORA, a preference stage trains on 8,800 reports and writes none. A reward stage with eight samples and three passes has to write, score, and train on 52,800 reports. For the hospital’s language model with 8 billion parameters, the training steps take about 13 hours for the pairs and 78 hours for the rewards. The writing of the samples comes on top in the second case. Both reports of a pair fit into the memory together, with about 29 of 48 GB before the encoder is added.

*The comparison.* The hospital therefore begins with pairs made from its own references. Half of the errors are omissions and denials, and half are false findings, wrong sides, and repetitions. Beside it, the same system is trained further with ordinary supervised training on the same scans for four passes. These are 8,800 reports as well, so that both trainings take about as long. For each kind, three learning rates are tried, and the best one is repeated with two further seeds. The comparison thus consists of ten trainings and takes five to six days on the hospital’s GPU.

*The decision.* The stage is accepted if, against the longer supervised training, it lowers the omissions by more than chance explains (see Lecture 1.3 §4), at a similar number of false findings, if denied findings and wrong sides do not increase by more than a limit fixed beforehand, and if the questions of the radiologists are still answered (see Lecture 4.1). The limit is needed because, without any real change, one of the two counts would rise by chance in more than half of such comparisons by our calculation. If the longer supervised training does as well, it is chosen, because it is simpler.

Time and memory of the hospital’s plan

The estimate uses the values of Lecture 3.2 §2 and Lecture 4.1 §6: a language model with 8 billion parameters, LoRA of rank 16, and all visual tokens of the scan. The encoder, the reading of the files, and the scoring are not included.

- **Reports.** The pairs give 8,800 reports to train on [Calculation: Reports in a preference stage of the hospital: 2,200 scans × 2 pairs × 2 reports = 8,800 reports to train on; 0 reports to write], and the rewards 52,800 [Calculation: Reports in a reward stage of the hospital: 2,200 scans × 8 reports × 3 passes = 52,800 reports to write, to score, and to train on].
- **Training steps.** If each report is processed separately with its scan, they take 13 and 78 hours [Calculation: Time of the training steps, one report at a time: Lecture 4.1 §6: 5.3 seconds for each scan with a report; Pairs: 8,800 × 5.3 = 13 hours; Rewards: 52,800 × 5.3 = 78 hours, without the writing of the reports]. At the lower speed that Lecture 4.1 also considers, they take about 22 and 131 hours [Calculation: The same at the lower speed: 784 trillion operations ÷ (24% of 366.5 trillion per second) = 8.9 seconds for each scan with a report; Pairs: 8,800 × 8.9 = 22 hours; Rewards: 52,800 × 8.9 = 131 hours].
- **Values of the old model.** Both kinds of loss compare the model with its old copy. For the pairs, which do not change, this is calculated once, in about 4 hours [Calculation: Values of the old model for the pairs: One forward pass: 244 trillion operations ÷ 147 trillion per second = 1.7 seconds; 8,800 reports × 1.7 = 4 hours]. A reward stage with a penalty needs the values for each of its 52,800 new reports.
- **Memory.** The weight of a pair depends on both of its reports, and both can be processed at the same time [Calculation: Memory for a pair, both reports at once: Lecture 3.2 §2: states 16.7 GB, one scan with recomputation 5.7 GB, scores of one report 0.26 GB; 16.7 + 2 × 5.7 + 2 × 0.26 = 28.6 GB].
- **All trainings.** Ten trainings take 5.6 days with the values of the old model [Calculation: Trainings of the hospital’s comparison: For each kind: 3 learning rates + 2 further seeds = 5 trainings, together 10; 10 × 13 hours + 4 hours for the old model = 134 hours, or 5.6 days], and about nine days at the lower speed.

Several reports for one scan can share the calculation of its visual tokens. This shortens both stages, and the reward stage more, because it has eight reports for each scan.

**To remember.** The control costs as much as the stage itself. Plan the time for both, and reduce the number of learning rates in both alike if it does not suffice, so that neither has the wider search.

A reward stage becomes reasonable under other conditions: with many scans, with several GPUs, and with a reward that has been tested on known errors (§2). It is also the natural choice where the result can be checked exactly, such as the overlap of an outline or the answer to a closed question. These are our judgements.

The comparison of the hospital would also be a useful small study. With the public reports of CT-RATE and a small language model, it needs the same two kinds of training with a few seeds each. Among the held papers on CT reports we found none that makes this comparison. For questions about single images, two studies trained both ways on the same examples, but only one of them states the same training setting for both, and it gave the two versions different instructions.

**To remember.** For a small group, the order is: supervised training with cheap remedies, then pairs made from references, then rewards. Go one step further only if the step before leaves an error that the next one can see.

## 7. Summary

Supervised fine-tuning counts all words of a given report equally. Training with rewards scores reports that the model has written itself. The scores of a group for the same scan are compared with their average. A report above it is pushed as a whole, with its errors, towards a higher probability, and one below it towards a lower one. For the constructed scan, the complete report received an advantage of 1.16, and a short report with two correct findings one slightly below zero.

A reward trains only what it sees. The published reward of NV-Reason-CT reacts to omitted and false findings in a list. It does not notice the wrong side of a nodule or a contradiction between list and text. The difference between the reward and its purpose is found by the training. On chest radiographs, a reward for RadGraph F1 led to reports of less than half the length. Three other rewards in the same study improved all scores. Normal sentences that were added by a rule raised GREEN by 0.08 as a mean over chest, abdomen, and pelvis, and by 0.03 for the chest.

In preference training, pairs replace the samples and the reward. For CT, the pairs of FORA were made by adding errors to reference reports. The model learns what separates the two reports, wanted or not. A penalty on the distance from the old model, small learning rates, and an early stop keep both kinds of training stable, and one system managed without the penalty.

All seven studies on CT volumes report a gain after an additional stage with rewards or pairs. None reports a comparison with an equally long supervised training on the same data, and in five of them the score was the reward itself or closely related to it. For questions about single images, two studies trained both ways on the same examples, and rewards were better on CT images. In one of them, however, the rewarded model had more updates, in the other only the rewarded model was asked to reason in writing, and neither study tested reports. Two report generators without such a stage reached F1 values similar to those of NV-Reason-CT. For a small hospital we therefore recommend supervised training with the cheap remedies first, and then a fair test of pairs.

**To remember.** Three preparations cost little and show whether the stage is needed and its reward suitable: sample several reports for each validation scan, calculate the reward for reports with known errors, and try weights and thresholds on the supervised model.

## 8. Open questions

We searched the held papers for the names of the methods and for words such as reward, preference, and self-critical, and for chains of reasoning that were exchanged or cut. The following questions remained open. Other publications may have answered them.

- **Do rewards or pairs help a CT report generator more than longer supervised training?** The missing comparison is described in §6. For questions about single images, two studies trained both ways on the same examples, and the results favoured rewards. In one of them the numbers of updates differed, and in the other the instructions.
- **How do radiologists judge reports from before and after such a stage?** Astra and NV-Reason-CT were tested with readers as finished systems. We found no test with readers of the stage alone.
- **Do wrong sides and denied findings increase or decrease?** FORA’s pairs contain changed sides, and an effect on the side alone is not reported in the held text. The studies with F1 as their score cannot answer this.
- **Which share of errors in the pairs is best?** FORA names the kinds of its pairs. We found no comparison of different shares.
- **How much of a gain in F1 is a shift of the threshold?** The AUROC of answers with probabilities (see Lecture 3.3 §4) would separate the two. Precision and recall do so only if both rise, or if one is compared at an equal value of the other.
- **Does a written chain influence the report of a CT model?** The exchange of chains in §2 is a cheap test for any system that writes one.

**To remember.** The first question fits a student project, because public data and a small language model suffice. Measure precision, recall, denied findings, and sides for all three trainings, and the AUROC if the model gives probabilities, so that the third and the fifth question are examined with it.

## 9. Check yourself

**Explain**

1.  Why does a supervised loss say little about the correctness of the findings in a report?
2.  Why is the reward of a report compared with the average of its group?
3.  Why can an update push a report with two correct findings and no error towards a lower probability?
4.  How do pairs from changed references differ from pairs that a score has ranked?
5.  (Research) What does the clip in the loss of GRPO prevent, and what does it not prevent?

**Estimate**

6.  The reference has four findings. A report of 250 tokens with complete form names two of them and one that is not there. Which reward does it receive under the reward of §1?

7.  The rewards of four reports are 1, 1, 2, and 2. Calculate the advantages with $G$ in the standard deviation. Then do the same for 1.00, 1.00, 1.00, and 1.01. What do you notice?

8.  A reference has four findings and eight normal statements. A report states one finding and all normal statements correctly and omits three findings. Which GREEN does our formula give? Which F1 over the findings?

9.  (Research) With $\beta = 0.1$, the logarithm of the probability has risen by 10 for the better report of a pair and fallen by 20 for the worse one. Which weight does this pair still have in the next step?

10. (Research) The old model continues with “no”, “small”, and another word with the probabilities 0.6, 0.3, and 0.1. The trained model gives 0.3, 0.6, and 0.1. Calculate the distance of §5. Assume that all words had this distance and that the average reward has risen by 0.01. Is the change worth it for $\beta = 0.02$, and for $\beta = 0.1$?

**Diagnose**

11. After a training with GREEN as the reward, GREEN rises from 0.40 to 0.50. The reports are longer, and the macro F1 is unchanged. What has probably happened, and which test would show it?
12. After a training on pairs, the recall rises from 30 to 50% and the precision falls from 80 to 60%. All worse reports in the pairs lacked a finding. What do you suspect?
13. A reward does not rise during the first hundred steps. Nearly all samples of each scan receive the same value. What do you change?
14. A paper reports a macro F1 of 0.50 after supervised training and of 0.56 after two further passes with rewards. It concludes that rewards improve the recognition of findings. Name two objections.

**Decide**

15. Your model often places findings on the wrong side. You can use a reward with a list of findings or pairs made from references. Which do you choose?
16. A colleague wants to use the F1 of the 18 findings as the reward and as the only final score. What do you suggest?
17. The hospital has funds for three trainings. It considers pairs with three different values of $\beta$. Which three trainings do you recommend?

Answers

1.  It averages over all words, and most of them are normal and easy to predict. A wrong finding concerns a few tokens. The model also continues correct beginnings and not its own (background).
2.  A reward has no meaning by itself, since scans differ in difficulty. The average shows what the model reaches on this scan at present (§1).
3.  Because the other reports of the group were better. In the example, report C has 1.58 and the group an average of 1.65 (§1).
4.  In changed references the error is known, the order is nearly certain, and the kind of error can be chosen. Ranked samples contain the real errors of the model and also the blind spots of the score (§3).
5.  It removes the gain of a further increase, once the probability of a token has changed by the set factor. It does not hold the probability fixed, because updates for other tokens can move it (§1).
6.  The F1 is 2 × 2 ÷ (3 + 4) = 0.57. The reward is 1.14 + 0.50 = 1.64 (§1).
7.  The average is 1.5 and the standard deviation 0.5, so the advantages are −1, −1, 1, and 1. In the second case the best report receives 1.73 and the others −0.58, although the rewards differ by 0.01. The division enlarges tiny differences to full size (§1).
8.  9 ÷ (9 + 3) = 0.75. The F1 is 2 × 1 ÷ (1 + 4) = 0.40 (§4).
9.  The difference is 30, and 0.1 × 30 = 3. The weight is 1 ÷ (1 + e³) = 0.05 (§3).
10. The distance is 0.3 × ln(0.3 ÷ 0.6) + 0.6 × ln(0.6 ÷ 0.3) + 0.1 × ln(1) = −0.208 + 0.416 + 0 = 0.21. With $\beta = 0.02$, 0.004 is subtracted, which is less than the gain of 0.01, so the change is worth it. With $\beta = 0.1$, 0.021 is subtracted, and it is not. The same shift is thus permitted or prevented by the choice of $\beta$ (§5).
11. The model has probably added normal sentences. Count normal and abnormal statements before and after, and let a rule add normal sentences to the old reports. If the rule gains as much, the rise of GREEN is no evidence of a better reading of the scan, and the unchanged F1 shows none either (§4).
12. The better report was always the longer one, so the model learned to write more. Pairs with added false findings are missing. Compare the number of findings with that of the references as well (§3).
13. The groups give nothing to compare. Choose scans on which the samples differ, use a reward with finer steps, and check whether the model has collapsed to one template (§1, §5).
14. The supervised model was not trained for two further passes, so longer training may be the reason. A higher F1 can also come from a lower threshold at equal recognition. Precision and recall, and a second supervised training, are missing (§2, §6).
15. Pairs in which the worse report has the wrong side. The list does not contain the side, so the reward cannot see the error. The number of wrong sides is counted separately before and after (§2, §3).
16. To keep another score for the end, for example the counts of omitted, false, and denied findings and the side, and to have some reports read by radiologists. If the F1 is both reward and final score, its rise says nothing about what the F1 does not see (background, §4).
17. The pairs with one value of $\beta$, and the longer supervised training, both from the same state. The third training repeats the better of the two with another seed. A second value of $\beta$ would give the pairs a wider search than the supervised training. Three values of $\beta$ without the supervised comparison cannot answer whether the pairs were worth it (§6).

## 10. Limits of the evidence

- **Constructed or calculated by us.** The four reports, the changed versions of report A, the example with GREEN, and the probabilities of the next word are constructed. The advantages depend on the form of the standard deviation. The statement on what each kind of reward sees follows from the definitions and was not measured. The hours for the hospital rest on the estimate in Lecture 4.1 for a language model of 8 billion parameters with all visual tokens and without the encoder.
- **Compared without equal training.** None of the seven studies on CT volumes reports a supervised model with as many further steps on the same data. Two have no supervised model in their comparison, and the other five compare the states before and after the stage. A control training that a paper leaves out would escape us. The two studies with equal examples concern questions about single images.
- **Tested by the authors.** All gains in §6, also those for single images, were measured by the makers of the systems. Only the comparison in the ULTRA paper contains released systems of others, and its authors compare them with their own.
- **Measured once.** No study in §6 states repeated trainings of the stage. The intervals of Astra and Rad-VL-JEPA describe the choice of the cases and not the chance in a training.
- **Transferred from chest radiographs.** The effects of different rewards on the length, the test of the penalty, and the agreement of GREEN with radiologists come from radiographs with much shorter reports.
- **Mostly abdominal.** The test with added normal sentences used data with few chest reports. Most of its gain came from the pelvis, and the gain for the chest was small.

The lecture leaves out stated confidence, which is treated in Lecture 3.3 §5, and the measurement of scores, which belongs to Lecture 4.4. Memory, sharing of work between GPUs, and the speed of sampling are treated in Lecture 4.5. How agents choose tools is the subject of Lecture 4.3.

Table of evidence

| Result                                                                                       | Source                                                     | Kind of evidence                                                              | Cases and conditions                                                                                                                                       |
|:---------------------------------------------------------------------------------------------|:-----------------------------------------------------------|:------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------|
| Rewards and advantages of four reports                                                       | our calculation with the reward of (Myronenko et al. 2026) | calculated                                                                    | constructed scan, standard deviation of the group                                                                                                          |
| Micro F1 0.385 and 0.592, precision about 79 and 67% by our calculation (see Lecture 3.3 §6) | (Er et al. 2026)                                           | preprint, separate training after the first supervised stage, not released    | 500 internal validation examinations, several body regions, automatic extraction                                                                           |
| Micro F1 0.487 and 0.550, further collections                                                | (Wang et al. 2026b)                                        | preprint, intervals over cases                                                | CT-RATE, 1,564 cases, BIMCV, INSPECT, and Merlin, all four also used for training, findings read by classifiers of the RadBERT kind, rewritten reports     |
| Dice 0.855 and 0.899, two further sets                                                       | (Wang et al. 2026i)                                        | preprint, no intervals, score in part the reward                              | outlines on public CT data, mostly of the abdomen                                                                                                          |
| Right answers 68.6 and 73.2%                                                                 | (Qian et al. 2026 (ACTOR))                                 | conference paper, score was the reward                                        | 4,214 closed questions out of 7,112 in the authors’ own test set                                                                                           |
| Right answers 70.2 and 83.8%                                                                 | (Chen et al. 2026b)                                        | preprint, score was the reward                                                | questions on volumes, half of the new examples from the training part of the benchmark                                                                     |
| Right answers on CT images 54.3 and 70.3%, and 51.7 and 66.3%                                | (Pan et al. 2025a), (Lai et al. 2025)                      | preprints, own methods, equal examples or passes, score was the reward        | single images, given answers, no reports                                                                                                                   |
| Macro F1 0.479 and 0.538, and 0.548 and 0.554                                                | (Wang et al. 2026d)                                        | preprint, one seed, intervals over patients                                   | validation cases that had been used before, findings and not reports                                                                                       |
| Gain by training of an agent, no value                                                       | (Roschewitz et al. 2026)                                   | preprint, values in a figure                                                  | CT-RATE and an external set                                                                                                                                |
| Macro F1 0.627, 0.602, and 0.487                                                             | (Yu et al. 2026)                                           | preprint, one protocol                                                        | 3,039 volumes of CT-RATE, own model among them                                                                                                             |
| Macro F1 0.623 and 0.603                                                                     | (Yu et al. 2026)                                           | preprint, same protocol                                                       | 1,564 volumes, one for each scan                                                                                                                           |
| Macro F1 0.628                                                                               | (Lee et al. 2026)                                          | preprint, own model                                                           | 3,002 volumes of CT-RATE, 0.625 on 3,039                                                                                                                   |
| Macro F1 0.592                                                                               | (Myronenko et al. 2026)                                    | preprint, own model                                                           | 3,002 volumes of CT-RATE                                                                                                                                   |
| RadGraph F1 0.190 and 0.201, length 207 and 93                                               | (Gundersen et al. 2025)                                    | preprint, own model                                                           | chest radiographs, test data from MIMIC-CXR                                                                                                                |
| GREEN 0.392 and 0.470 as a mean of three regions, chest 0.260 and 0.287                      | (Baharoon et al. 2025)                                     | conference paper, no further training, after findings added by a second model | 400 validation cases of AMOS-MM, mostly abdomen and pelvis                                                                                                 |
| GREEN higher by 0.010 for a denied finding                                                   | (Li et al. 2026b)                                          | preprint, statistical relation                                                | 7,820 reports of five systems on validation scans of CT-RATE, four of them variants of the authors, interval 0.002 to 0.020, over 14 systems zero included |
| F1 0.506 and 0.463 with and without the penalty                                              | (Guo et al. 2026a)                                         | conference paper, own model                                                   | chest radiographs of MIMIC-CXR, 14 categories read by CheXpert, average not stated, single trainings                                                       |
| Agreement of GREEN with radiologists 62%                                                     | (Ostmeier et al. 2024 (GREEN))                             | conference paper, own score                                                   | pairs for chest radiographs of ReXVal and MIMIC-CXR, 100 before the disputed ones were left out, interval 49 to 75%                                        |

**To remember.** If you use a value from this lecture, take the kind of average and the comparison with it. The same system can appear with a micro F1 of 0.550 and a macro F1 of 0.487, or with macro F1 values of 0.627 and 0.592 from two groups.

## Further reading

- Myronenko et al. (2026): *NV-Reason-CT*, a complete published reward for CT reports, and the demand for controlled trainings (Myronenko et al. 2026).
- Er et al. (2026): *FORA*, pairs made from reference reports for CT and chest radiographs (Er et al. 2026).
- Wang et al. (2026): *Astra*, a reward for attributes, with results on several collections (Wang et al. 2026b).
- Wang et al. (2026): *Rad-VL-JEPA*, a reward for the choice of questions, with intervals for four sizes of model (Wang et al. 2026d).
- Roschewitz et al. (2026): *RadAgent*, on the change of a reward during the training (Roschewitz et al. 2026).
- Pan et al. (2025): *MedVLM-R1*, supervised training and rewards on the same 600 questions (Pan et al. 2025a).
- Lai et al. (2025): *Med-R1*, the same comparison for eight kinds of medical images (Lai et al. 2025).
- Gundersen et al. (2025): different rewards for the same model of chest radiographs (Gundersen et al. 2025).
- Guo et al. (2026): *REVA-PO*, on the penalty and its failure in long trainings (Guo et al. 2026a).
- Yu et al. (2026): *ULTRA*, released systems and a supervised model under one protocol (Yu et al. 2026).
- Shao et al. (2024): *DeepSeekMath*, the origin of GRPO (Shao et al. 2024).
- Rafailov et al. (2023): *Direct preference optimisation*, the loss of a pair and its derivation (Rafailov et al. 2023).
- Chen et al. (2025): whether written chains mention what decided the answer (Chen et al. 2025a).

## References

- Azar et al. 2023. A General Theoretical Paradigm to Understand Learning from Human Preferences. https://arxiv.org/abs/2310.12036
- Baharoon et al. 2025. ReXGroundingCT: A 3D Chest CT Dataset for Segmentation of Findings from Free-Text Reports. https://arxiv.org/abs/2507.22030
- Bumgardner et al. 2026. Curriculum-Driven 3D CT Report Generation via Language-Free Visual Grafting and Zone-Constrained Compression. https://arxiv.org/abs/2603.23308
- Chen et al. 2025a. Reasoning Models Don't Always Say What They Think. https://arxiv.org/abs/2505.05410
- Chen et al. 2026b. UniReason-Med: A Shared Grounded Reasoning Interface for 2D-to-3D Transfer in Medical VQA. https://arxiv.org/abs/2606.11740
- DeepSeek-AI et al. 2025. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. https://arxiv.org/abs/2501.12948
- Er et al. 2026. Reliable and grounded reporting of any computed tomography scan with FORA. https://arxiv.org/abs/2611.32823
- Ethayarajh et al. 2024. KTO: Model Alignment as Prospect Theoretic Optimization. https://arxiv.org/abs/2402.01306
- Gao et al. 2022. Scaling Laws for Reward Model Overoptimization. https://arxiv.org/abs/2210.10760
- Gundersen et al. 2025. Enhancing Radiology Report Generation and Visual Grounding using Reinforcement Learning. https://arxiv.org/abs/2512.10691
- Guo et al. 2026a. REVA-PO: Stabilizing Reinforcement Learning for Chest X-ray Report Generation. https://arxiv.org/abs/2607.10147
- Lai et al. 2025. Med-R1: Reinforcement Learning for Generalizable Medical Reasoning in Vision-Language Models. https://arxiv.org/abs/2503.13939
- Lee et al. 2026. Closing the Perception-Report Gap in Chest CT Reporting through Autoregressive Finding Decisions. https://arxiv.org/abs/2611.36668
- Li et al. 2026b. Positive, Negative, or Unmentioned: Constrained 3D CT Report Generation via Masked Diffusion. https://arxiv.org/abs/2611.38834
- Liu et al. 2025a. Understanding R1-Zero-Like Training: A Critical Perspective. https://arxiv.org/abs/2503.20783
- Miura et al. 2020. Improving Factual Completeness and Consistency of Image-to-Text Radiology Report Generation. https://arxiv.org/abs/2010.10042
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Ostmeier et al. 2024 (GREEN). GREEN: Generative Radiology Report Evaluation and Error Notation. https://aclanthology.org/2024.findings-emnlp.21.pdf
- Pan et al. 2025a. MedVLM-R1: Incentivizing Medical Reasoning Capability of Vision-Language Models (VLMs) via Reinforcement Learning. https://arxiv.org/abs/2502.19634
- Qian et al. 2026 (ACTOR). ACTOR: Agentic CT Reasoning with Radiologist-Aligned Actions. https://aclanthology.org/2026.emnlp-main.2402.pdf
- Rafailov et al. 2023. Direct Preference Optimization: Your Language Model is Secretly a Reward Model. https://arxiv.org/abs/2305.18290
- Rennie et al. 2016. Self-critical Sequence Training for Image Captioning. https://arxiv.org/abs/1612.00563
- Roschewitz et al. 2026. RadAgent: A tool-using AI agent for stepwise interpretation of chest computed tomography. https://arxiv.org/abs/2604.15231
- Schulman et al. 2017. Proximal Policy Optimization Algorithms. https://arxiv.org/abs/1707.06347
- Sellergren et al. 2025. MedGemma Technical Report. https://arxiv.org/abs/2507.05201
- Shao et al. 2024. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. https://arxiv.org/abs/2402.03300
- Shukla et al. 2026 (MLMI). A Unified 3D Vision-Language Framework for Structured Multi-Study Volumetric Report Generation. https://papers.miccai.org/miccai-2026-sat/paper/MLMI_016.pdf
- Wang et al. 2026b. Astra: a generalizable report generation foundation model for 3D computed tomography. https://arxiv.org/abs/2605.31437
- Wang et al. 2026d. Decoupling Perception from Generation for Agentic 3D CT Report Generation. https://arxiv.org/abs/2611.29167
- Wang et al. 2026i. MedVol-R1: Reward-Driven Evidence Grounding for Volumetric Reasoning Segmentation. https://arxiv.org/abs/2605.26621
- Xiao et al. 2025. Online Iterative Self-Alignment for Radiology Report Generation. https://arxiv.org/abs/2505.11983
- Yu et al. 2025. DAPO: An Open-Source LLM Reinforcement Learning System at Scale. https://arxiv.org/abs/2503.14476
- Yu et al. 2026. ULTRA: A Unified Lifted Transformer for 3D CT Vision-Language Pretraining with 2D X-rays. https://arxiv.org/abs/2612.00288
