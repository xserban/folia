# Training Stages and Data Mixtures

Source: https://xserban.github.io/folia/ct-vlm/posts/p4-1-curricula/ · Version 0.27 (2026-12-28) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Bumgardner et al. 2026, III-C Four-Phase Curriculum Learning, ‘III-C 3 Phase 3: Generative Fine-Tuning’], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains why systems for CT reports are trained in stages, how often each example is seen when data are mixed, and what a later stage can destroy. The lecture assumes Lecture 1.3 on the scores, Lecture 2.1 on the projector, and Lecture 3.2 on the fine-tuning of the language model.*

## Introduction

A system that writes CT reports is seldom trained in one piece. RadSight, a model for chest X-rays and CT, was trained in four stages. First its encoders learned to deliver vectors that a fixed language model can use. Then the whole model practised single properties of findings, after that diagnoses, and only at the end complete reports. Into the last two stages its authors mixed examples from earlier ones, so that the model would not lose what it had learned (Liu et al. 2026a).

Such a recipe contains many decisions that a paper states in one line. This lecture takes them apart with three questions.

- Which parts are trained in a stage, on which data, and for how many steps?
- How often does the model see each example, if several collections are mixed?
- What does a later stage destroy, and what protects against it?

A fourth question follows from these. If a training in stages gives better reports than a training on everything at once, is the order the reason? The answer is less certain than most papers suggest, because the stages usually also change how often the reports are seen.

**Running example.** The constructed hospital of Lecture 3.2 has 2,200 chest CTs with reports for training, 400 for validation, 400 for a final test, and one graphics processor (GPU) with 48 GB. It has obtained a system that was already trained on public chest CTs. The system writes reports and answers questions such as “Is there a pericardial effusion?”. This is fluid in the sac around the heart, and a large amount can hinder its beat. The hospital wants reports in its own style. Its radiologists also use the questions. If the system is now trained on 2,200 reports and nothing else, will it still answer them?

**Outline.** The background shows what the examples of different stages look like and explains how a training is counted. §1 describes a stage as a choice of parts, data, and steps, and compares five systems. §2 contains the main calculation, the number of times each example is seen in a mixture. §3 collects what was measured about forgetting between stages, and §4 the remedies. §5 asks what the studies show about the order. §6 puts together a plan for the hospital. How much of the language model to train, and what this costs in memory, is the subject of Lecture 3.2 and is not repeated here.

**To remember.** When you read a recipe with stages, write down for each stage the trained parts, the data, and the number of times each example is seen. The third entry is usually missing and has to be calculated.

## Background

**In short.** The same scan can serve as a training example in several ways: with its report, with a question, or with the position of a finding. A training is counted in examples drawn, in steps, and in passes over the data. The three numbers are easily confused. Most results below are a score for the findings that a generated report states.

### One scan, four examples

A CT system of the usual design has three parts (see Lectures 2.1 and 3.1). The *encoder* turns the scan into vectors, the visual tokens. The *projector* brings these into a form that the language model can receive. The *language model* writes the text. A training example consists of a scan, a request, and an answer, and the training changes some of the parts so that the answer becomes more probable.

**The constructed scan as training data.** The scan used throughout this series shows a nodule of 6 mm in the right lower lobe, a small pleural effusion on the left, calcium in the coronary arteries, and a small pericardial effusion. A few nodules are early cancers. A pleural effusion is fluid beside the lung, and its side decides where it is drained. The calcium is a sign of diseased arteries. Enlarged lymph nodes, which this scan does not show, can be a sign of infection or cancer (see Lecture 1.1). Examples of four kinds can be made from it. All answers are constructed.

| Kind     | Request                                | Answer                                                                                                                                    |
|:---------|:---------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------|
| Report   | Write the findings.                    | Small pleural effusion on the left. Nodule of 6 mm in the right lower lobe. Trachea and main bronchi are open. No enlarged lymph nodes. … |
| Question | Is there a pericardial effusion?       | Yes, a small one.                                                                                                                         |
| Property | On which side is the pleural effusion? | Left.                                                                                                                                     |
| Position | Where is the nodule?                   | A box with six coordinates.                                                                                                               |

The kinds differ in two respects that matter later. A report has some hundreds of tokens, and the other answers have a few. A report also has a fixed style. It is commonly divided into the *findings*, which describe what is seen, and the *impression*, a short conclusion. Most of its sentences may state that something is normal. For the reports of CT-RATE, one group of authors estimates that about 90% of the tokens describe normal anatomy [Bumgardner et al. 2026, III-C Four-Phase Curriculum Learning, ‘III-C 3 Phase 3: Generative Fine-Tuning’]. Lecture 3.3 (background) counts statements instead of tokens in another collection and finds that 71% are negative.

**To remember.** Look at some examples of every collection before you mix them. The length of the answers and the share of normal sentences decide what the model practises.

### Draws, passes, and steps

A training takes examples from a collection, a few at a time. Each example taken is one *draw*. The examples that are processed together before the weights change form a *batch*, and each change of the weights is one *step*. A pass is complete when as many examples have been drawn as the collection contains. The number of draws is therefore the number of steps times the size of the batch. It is also the number of passes times the size of the collection.

As long as there is only one collection, passes and steps lead to the same statement. With several collections they do not. “Two passes” then refers to the mixture as a whole, and a small collection inside it may have been used six times. §2 shows how.

**To remember.** Convert every training into draws first. The draws from one collection, divided by its size, show how often each of its examples was seen on average. Compare the number of steps as well, because the same draws in larger batches change the weights less often.

### Scores in this lecture

The F1 is calculated for each finding from the reports, by a program that reads which findings a report states. Its average over the findings is the macro F1 (see Lecture 1.3 §3). For CT-RATE, the program is a version of RadBERT in the papers of RadSight [Liu et al. 2026a, D.4 Report Generation Evaluation Metrics], Ker-VLJEPA [Bumgardner et al. 2026, III-A Problem Formulation], VividMed [Luo et al. 2024, Table 3], and Astra [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.4 Evaluation protocol’]. The macro F1 lies between 0 and 1. In the studies on CT-RATE there are 18 findings. The micro F1 counts all findings together, so that frequent ones weigh more. RaTEScore compares the medical terms of two reports. BLEU and ROUGE compare the wording. For questions with a fixed answer the *accuracy* is given in per cent. General knowledge is often tested with MMLU, a collection of multiple-choice questions from many subjects without images.

None of these scores covers all abilities of a system. A model can gain in macro F1 and at the same time stop answering questions. Nearly all results below come from single trainings by the authors of the tested system, and a difference of 0.01 between two of them cannot be told from chance (see Lecture 3.2, background).

**To remember.** Choose one score for each ability that the system must keep. The score of the last stage says nothing about the abilities of the earlier ones.

## 1. What a stage is

**In short.** A stage is defined by three decisions: which parts are trained, on which data, and for how many steps. Five systems for CT decided them in five ways. Stages can protect a good part from noise, make use of data without reports, or put easy tasks before hard ones. Often a paper gives such a reason and does not test it.

### Three decisions

A new stage begins whenever the trained parts or the data change, or with them the goal of the training. The number of steps decides how long it lasts. It takes over the weights that the previous stage has left. Everything that a stage teaches therefore has to survive in the weights through all later stages.

The simplest common recipe has two stages and comes from LLaVA, a model for photographs (Liu et al. 2023a). The projector is trained first, with the encoder and the language model fixed. Afterwards the projector and the language model are trained on requests with answers. CT-CHAT took over this scheme. In its first stage the language model is frozen and the projector is trained on reports [Hamamci et al. 2024b, Developing the CT-CHAT model]. In the second, the projector and a small addition to the language model, LoRA, are trained on long and short answers, multiple choice, and reports [Hamamci et al. 2024b, Developing the CT-CHAT model]. The encoder of CT-CHAT stays fixed throughout.

**Figure 1.** The same three parts are trained in very different orders. Each column is a stage, and each row a part of the system. *Try:* change the system. *Simplified:* only the three common parts are shown, and stages in which the encoder learned alone before the system was put together are left out unless the paper counts them. In Ker-VLJEPA, everything that is trained apart from LoRA is counted as the projector. This includes layers inside the language model, which §3 explains.

Figure 1 compares five systems. RadSight trains the encoders and projectors first, with a fixed language model [Liu et al. 2026a, Section 4.2 Progressive Perception-Driven Learning], and from the second stage on everything together [Liu et al. 2026a, Section 4.3 Training Objectives]. U-VLM moves in the opposite direction. Its encoder learns to outline organs, then to name diseases, and then serves for reports [Shi et al. 2026, Abstract], and in one comparison the reports were better when it stayed fixed in the last stage (see Lecture 3.2 §5). NV-Reason-CT has only one stage of this kind, in which encoder, projector, and language model are trained together [Myronenko et al. 2026, Figure 4] on all tasks, followed by a training with rewards (see Lecture 4.2). Ker-VLJEPA has four stages, of which the last changes only LoRA. It is the main case of §3.

**To remember.** Plan the stages from the end. Put last what the finished system must do best, because everything that was taught earlier has to survive the later stages.

### Reasons for stages

Papers give four kinds of reasons. They are worth separating, since each can be tested in a different way.

- **Protection from noise.** A new projector delivers vectors without meaning. If a good part is trained beside it from the first step, this part adapts to the noise. This speaks for training the projector alone at the beginning. Lecture 3.2 §5 describes how thin the evidence is for CT.
- **More data.** Outlines of organs, lists of diseases, and boxes exist for scans that have no report. In U-VLM each stage can use a different data set [Shi et al. 2026, Abstract]. The stages of encoders in Lecture 1.2 §6 have the same purpose.
- **An order of difficulty.** The model is to recognise a property before it names a disease, and a disease before it writes a report. Training from easy to hard is called a *curriculum*.
- **Limits of the computer.** A stage with a frozen part needs less memory. In MedVL-SAM2, a CT model that also draws outlines, a step in the first two stages processed 128 examples [Xing et al. 2026, IV-B Multi-Stage Training], and in the last stage 8 [Xing et al. 2026, IV-B Multi-Stage Training].

The first and the last reason concern the training itself. The second is an argument for more data and not for an order, because the additional data could also be mixed in. Only the third claims that the order itself teaches something. §5 returns to this distinction.

**To remember.** Ask which of the four reasons a stage serves. If it only brings in more data, compare it with a mixture before you accept the additional work.

### The end of a stage

A stage can last a fixed number of passes, or it can end when a score on validation cases no longer rises. Ker-VLJEPA kept the state with the best score. In its third stage the best state was reached after 9 of up to 50 passes, and in the fourth after 8 of up to 30 [Bumgardner et al. 2026, IV-B Implementation Details]. MedGemma’s makers chose the state with several scores [Sellergren et al. 2025, Section 2.2 Modeling Methodology, ‘Multimodal Decoder Pretraining’], on reports and on questions from three specialties. The second practice has an advantage. A state that is best for the reports may already have lost the answers to questions, and only a score for both would show it.

The choice uses up the validation cases. A state that was selected as the best of many on the same cases on which it is reported looks better than it is. In Ker-VLJEPA the selection and the published result both rest on the validation set of CT-RATE, and no separate test set is mentioned.

**To remember.** End a stage with the scores of all abilities that must survive, and save its last state. Report the final result on patients who were not used for any of these choices.

A dispute among general models on the first stage

Whether the projector should be trained alone at first is disputed even for photographs, where such tests are cheap.

- **Against.** The authors of Prismatic compared the two-stage scheme with a training that starts with both parts at once. The single stage was better on average [Karamcheti et al. 2024, Section 4.1 Optimization Procedure], and it saved 20 to 25% of the cost [Karamcheti et al. 2024, Section 4.1 Optimization Procedure].
- **For.** The authors of Cambrian-1 tested the statement with other encoders and with none, 0.5, or 1.2 million examples in the first stage. The first stage helped, and more examples in it helped more [Tong et al. 2024, Section 3.3 Instruction Tuning Recipes].

The studies differ in the encoders and in the data of the first stage, and Cambrian-1 also varied how many examples were seen in all. A longer training is thus a possible part of its gain. For a CT encoder with a small data set neither result can be taken over.

**To remember.** Treat the first stage as a cheap precaution. If it takes a large part of your computing time, test the training without it.

## 2. Mixtures

**In short.** If several collections are mixed, each has a share of the draws. How often one of its examples is seen depends on the share, on the length of the training, and on the size of the collection. A small collection with a large share is seen many times. In RadSight’s last stage, half of all examples are reports. By our calculation, each report is seen about 5.8 times in this stage, although it has only two passes. Long answers can also dominate the training, even if they are few.

### Shares and passes

A mixture is a list of collections with a share for each. If a collection holds $n$ examples, has the share $s$, and $N$ examples are drawn in all, each of its examples is seen

$$
\text{times seen} = \frac{s\,N}{n}
$$

times on average. The share alone says nothing about repetitions. A share of 10% can mean that an example is seen a hundred times or almost never.

The last stage of RadSight is a good example, because its paper gives nearly all numbers (Liu et al. 2026a). The new data are about 363,000 scans or X-ray images with reports [Liu et al. 2026a, Section 4.2 Progressive Perception-Driven Learning]. Old examples are added to prevent forgetting: 10% of the perception stage and 20% of the diagnosis stage [Liu et al. 2026a, C.4 Training Details]. Those stages had 4.56 million [Liu et al. 2026a, Section 4.2 Progressive Perception-Driven Learning] and 3.00 million [Liu et al. 2026a, Section 4.2 Progressive Perception-Driven Learning] new examples. This gives 1.06 million old examples, almost three times as many as there are reports .

> **Calculation.** Old examples in RadSight’s last stage: Perception: 10% of 4.56 million = 0.456 million; Diagnosis: 20% of 3.00 million = 0.600 million; Together 1.056 million

The authors did not want the reports to be a minority. If the new data are fewer than the old ones, they are repeated until both are equal in number [Liu et al. 2026a, C.4 Training Details]. We read this as 1.06 million old examples and as many reports in each pass. The size of the stage in the table of the paper, 2.12 million examples and 2 passes [Liu et al. 2026a, Table 9], agrees with this reading .

> **Calculation.** Size of the last stage: 1.056 million old + 1.056 million reports = 2.11 million; The table of the paper gives 2.12 million, so our reading of the rule fits

The number we look for follows. In two passes 4.22 million examples are drawn, half of them reports, from a set of 363,000. In the last stage, each report is seen about 5.8 times . An example of the perception stage is drawn 0.2 times on average in the same stage . For the model with 4 billion parameters, the stage has about 4,100 steps . The paper speaks of two passes, and this is right for the mixture. It holds for neither of its parts.

> **Calculation.** How often each report is seen: Two passes: 2 × 2.112 = 4.224 million draws; Half of them are reports: 2.112 million; 2.112 ÷ 0.363 = 5.8

> **Calculation.** How often an example of the perception stage is seen in the last stage: Two passes × 0.456 million = 0.912 million draws; 0.912 ÷ 4.56 = 0.2 on average

> **Calculation.** Steps of the last stage: 4.224 million ÷ 1,024 examples in a step = 4,125

The calculation rests on four assumptions.

- The rule of repetition was used as we read it. The size of the stage supports this.
- Reports and old examples are drawn evenly within their collections.
- Only the draws in the last stage are counted. The first stage also used images with their reports [Liu et al. 2026a, Section 4.2 Progressive Perception-Driven Learning], for two passes, and the paper does not say how many of them return at the end. Those that do were seen twice more (§5).
- One image or scan with its report is one example. In the last stage, 75.1% are X-ray images and 24.9% CT scans [Liu et al. 2026a, B.4 Training Data Distribution Details].

**Figure 2.** The more old data are mixed in, the more often each report is repeated. The upper bar shows the examples that exist, the lower bar those drawn in one pass of RadSight’s last stage. *Try:* change the amount of old data, and the number of passes. *Simplified:* only the published amount was trained. The others follow from the rule of the paper and were calculated by us.

Figure 2 shows a side effect of the rule. More old data lead to more repetitions of the new data, because the shares are kept equal. The protection of the old abilities and the length of the training on reports change together. A comparison with and without old data would thus measure both.

**To remember.** Calculate for every collection its share times the number of draws, divided by its size. High values are a reason to look for learning by heart, also if they equal the number of passes, and values far below one mean that most of the collection was never used.

### Another share, or another length

What happens if one of the numbers is changed? With the number of draws fixed at 4.22 million, a share of 25% for the reports lets each be seen 2.9 times, and a share of 75% 8.7 times . With the share fixed at one half and only half as many draws, it is again 2.9 times . Two trainings can therefore agree in the repetitions and differ in everything else.

> **Calculation.** Reports with other shares, 4.224 million draws: Share 25%: 0.25 × 4.224 ÷ 0.363 = 2.9; Share 50%: 0.5 × 4.224 ÷ 0.363 = 5.8; Share 75%: 0.75 × 4.224 ÷ 0.363 = 8.7

> **Calculation.** Half the steps at a share of one half: 0.5 × 2.112 ÷ 0.363 = 2.9

The table adds two cases without the rule: reports and old data simply put together, and reports alone.

| Last stage of RadSight                                           | Share of the reports | Each report is seen |
|:-----------------------------------------------------------------|---------------------:|--------------------:|
| As published, two passes                                         |                  50% |           5.8 times |
| The same shares, one pass                                        |                  50% |           2.9 times |
| Reports and old data put together without repetition, two passes |                  26% |           2.0 times |
| No old data, two passes                                          |                 100% |           2.0 times |

In the last two rows the reports are seen equally often. The old data then cost additional steps and take nothing from the reports . In the first row they multiply the repetitions. Which of the three is meant by “we add replay” has to be read from the numbers of a paper.

> **Calculation.** The last stage without repetition of the reports: Share: 0.363 ÷ (0.363 + 1.056) = 26%; Two passes: each report is seen 2 times

Is a report that is seen 5.8 times seen too often? In the held papers, which are the publications collected for this series, we found no study that answers this for CT reports. Every such statement in this lecture rests on a search of these papers. DeepTumorVQA, a study with questions on CT slices, mostly on organs and tumours of the abdomen, tried one to four passes with all other settings unchanged. The accuracy was 61.2, 64.8, 66.3, and 65.9% [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘Hyperparameter sensitivity’]. Three passes were better than one, and the small step down at the fourth may be chance (see Lecture 3.2 §5). Overfitting depends on what is trained, on the learning rate, and on the number of different scans. It is found with validation cases and not with this calculation (see Lecture 3.2, background). The calculation only says where to look first.

**To remember.** Fix the number of draws of the new data first and add the old data on top. Then the length of the training on reports stays the same, and you can see what the old data do.

### Share of the examples and share of the loss

The training follows the loss, the number that is to become small. In the usual form every token of an answer counts equally. A report with 250 tokens then weighs as much as fifty answers with 5 tokens. If half of the examples are reports and half are short answers, the short answers supply only about 2% of the loss, if every token has about the same loss . On paper the mixture is balanced, and in effect the model practises reports.

> **Calculation.** Share of the short answers in the loss: Two reports and two short answers: 2 × 5 ÷ (2 × 5 + 2 × 250) = 2%

RadSight avoids this. Its loss is averaged within each answer [Liu et al. 2026a, Section 4.3 Training Objectives] before the examples are added, so that a short answer counts as much as a report. The share of the examples is then also their weight in the loss. This has its own price, since each single word of a report counts less. The paper does not compare the two forms. NV-Reason-CT adds up all tokens of an answer [Myronenko et al. 2026, Section 3.6 Supervised fine-tuning], so that a long report weighs more than a short answer. For most of the other systems in this lecture we found no statement on which form was used.

**To remember.** Find out whether your program averages the loss over tokens or over examples. If it averages over tokens, count the shares of a mixture in tokens of the answers.

### The content of the answers

A mixture can also be changed inside the reports. Two studies on chest CT did so, and both attacked the many sentences on normal findings.

The authors of Ker-VLJEPA saw their model collapse to general descriptions of normal anatomy. They blame the tokens on normal anatomy, which dominate the training [Bumgardner et al. 2026, III-C Four-Phase Curriculum Learning, ‘III-C 3 Phase 3: Generative Fine-Tuning’]. For their third stage they replaced the reports by short texts on the positive findings only, in random order [Bumgardner et al. 2026, III-C Four-Phase Curriculum Learning, ‘III-C 3 Phase 3: Generative Fine-Tuning’]. A normal scan received one fixed sentence [Bumgardner et al. 2026, III-C Four-Phase Curriculum Learning, ‘III-C 3 Phase 3: Generative Fine-Tuning’]. The best macro F1 on CT-RATE rose from 0.304 to 0.427 [Bumgardner et al. 2026, Table in V-D Component Ablation]. This gain need not come from the text alone. Between the two runs, Table II of the paper lists two other changes, after which the F1 had not risen. One of them, an additional loss for naming the findings [Bumgardner et al. 2026, III-C Four-Phase Curriculum Learning, ‘III-C 3 Phase 3: Generative Fine-Tuning’], is part of the final third stage. The two models also wrote different kinds of reports, complete ones and lists of positive findings (§3).

Astra, a model for chest and abdomen, had a second reason. Its data come from several hospitals with different styles. A language model rewrote all reports in a fixed order of the organs [Wang et al. 2026b, Section 2.1 Overview of Astra framework] and removed the negative statements [Wang et al. 2026b, Section 2.1 Overview of Astra framework]. The same model was trained on original and on rewritten reports (Wang et al. 2026b).

| Test data       | Original reports                   | Rewritten reports                  | Significant, according to the paper |
|:----------------|:-----------------------------------|:-----------------------------------|:------------------------------------|
| CT-RATE, chest  | 0.446 [Wang et al. 2026b, Table 1] | 0.487 [Wang et al. 2026b, Table 1] | yes                                 |
| BIMCV, chest    | 0.291 [Wang et al. 2026b, Table 1] | 0.293 [Wang et al. 2026b, Table 1] | no                                  |
| INSPECT, chest  | 0.441 [Wang et al. 2026b, Table 1] | 0.450 [Wang et al. 2026b, Table 1] | no                                  |
| Merlin, abdomen | 0.451 [Wang et al. 2026b, Table 1] | 0.463 [Wang et al. 2026b, Table 1] | yes                                 |

The table gives the micro F1. All four collections were also used for the training. The gain is clear on CT-RATE and small elsewhere. For two other scores with the same pattern, the authors explain the difference by the smaller number of standard negative sentences in INSPECT and BIMCV [Wang et al. 2026b, Section 2.2 CTRgDB lays the foundation for generalizable CT report generation]. The rewriting changed the order, the comparisons with earlier scans [Wang et al. 2026b, Section 2.1 Overview of Astra framework], and the negative statements together. What the removal of the negative statements contributed was not measured. It also has a price in use. A report without negative statements does not tell the physician whether an organ was examined.

**To remember.** If the reports of a model become uniform and normal, look at the share of normal sentences in the training text before you change the model. Decide how the missing negative statements return in the final report.

### Choosing a share

How large should the share of general or of old data be? In the held papers we found no rule that rests on a test, and no test of a share for CT reports. The language part of MedGemma was trained with medical images at a weight of 10%, for about five passes over them [Sellergren et al. 2025, Section 2.2 Modeling Methodology, ‘Multimodal Decoder Pretraining’]. If the weight counts examples, 50 examples were drawn for each medical image, and 45 of them were general . Hulu-Med, a general medical model, compared mixtures and found the best results at three medical examples to one general one, and as many examples without images as with them [Jiang et al. 2025, Analysis of Model Design and Data Curation]. The two recipes lie far apart. They began with different models and had different aims, and neither paper reports a test of the share on CT reports.

> **Calculation.** Examples in the training of MedGemma’s language model: 5 passes over the medical set of size n, at a share of 10%; 5 × n ÷ 0.1 = 50 × n examples in all; If the weight counts examples, as we assume

For an encoder there is a test on CT. CT-CLIP was trained on CT-RATE together with a quarter, a half, three quarters, or all [Wang et al. 2026b, Section 4.4 Scaling CT vision–language pretraining with Astra-generated reports] of 84,839 further scans, for which Astra had written the reports. According to the authors of Astra, the naming of findings improved with the added pairs [Wang et al. 2026b, Section 3 Discussion]. The amount of data grew with the share, so this is no test of the share alone either.

Methods exist that find the shares automatically during the training of large language models. We found none in use for a CT model.

**To remember.** Do not copy a share from a paper with other sizes. Copy the number of times each example was seen, calculate the share from it, and test one smaller and one larger value.

## 3. Forgetting between stages

**In short.** A later stage can destroy what an earlier one has taught. On chest CT this was followed in most detail for Ker-VLJEPA, whose last stage trains on complete reports. The paper gives several values for this stage, and they do not agree: a large loss, a small loss, and a small gain. They were measured in different ways. Before a lower score is called forgetting, it has to be excluded that only the task or the form of the answer has changed.

### The last stage of Ker-VLJEPA

Ker-VLJEPA is a model for reports on chest CT with a language model of 3 billion parameters (Bumgardner et al. 2026). In its third stage it learns to describe only positive findings (§2). The reports for the comparison on CT-RATE are complete, so a fourth stage trains it on the original text of the reports [Bumgardner et al. 2026, III-C Four-Phase Curriculum Learning, ‘III-C 4 Phase 4: Raw Narrative Fine-Tuning’]. The visual tokens enter the language model through additional layers, which we call the *visual connection*. LoRA changes the attention layers of the language model.

The authors needed five attempts [Bumgardner et al. 2026, III-C Four-Phase Curriculum Learning, ‘III-C 4 Phase 4: Raw Narrative Fine-Tuning’] for this stage. The table gives the best macro F1 of each. The best value of the third stage was 0.446 [Bumgardner et al. 2026, Table in IV-C Main Results, ‘IV-C 3 Warm Bridge Effectiveness’].

| Attempt | Held fixed or limited                                                |                                                                                                              Best macro F1 |
|:--------|:---------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------:|
| 1       | nothing                                                              | 0.297 [Bumgardner et al. 2026, Table in III-C Four-Phase Curriculum Learning, ‘III-C 4 Phase 4: Raw Narrative Fine-Tunin…] |
| 2       | LoRA fixed for three passes                                          | 0.289 [Bumgardner et al. 2026, Table in III-C Four-Phase Curriculum Learning, ‘III-C 4 Phase 4: Raw Narrative Fine-Tunin…] |
| 3       | penalty on changes of the weights, and two further terms in the loss | 0.274 [Bumgardner et al. 2026, Table in III-C Four-Phase Curriculum Learning, ‘III-C 4 Phase 4: Raw Narrative Fine-Tunin…] |
| 4       | penalty on changes of the weights                                    | 0.304 [Bumgardner et al. 2026, Table in III-C Four-Phase Curriculum Learning, ‘III-C 4 Phase 4: Raw Narrative Fine-Tunin…] |
| 5       | visual connection fixed, and penalty on changes of the weights       | 0.418 [Bumgardner et al. 2026, Table in III-C Four-Phase Curriculum Learning, ‘III-C 4 Phase 4: Raw Narrative Fine-Tunin…] |

The authors conclude that the visual connection decides what the model looks at, and LoRA how it writes [Bumgardner et al. 2026, III-C Four-Phase Curriculum Learning, ‘III-C 4 Phase 4: Raw Narrative Fine-Tuning’]. They state that training on the original reports, with their many normal sentences, damages the visual connection and with it the detection of findings [Bumgardner et al. 2026, III-C Four-Phase Curriculum Learning, ‘III-C 4 Phase 4: Raw Narrative Fine-Tuning’].

The table fits this explanation and does not prove it. From the first to the fifth attempt two measures were added, the penalty and the fixed connection. The penalty alone, in the fourth attempt, gained 0.007. Adding the fixed connection to it gained 0.114 . The table thus shows that fixing the connection went with a large gain when a penalty was present. No attempt fixed the connection alone, so it remains open whether the penalty is needed beside it. For the final version the paper states that the penalty applies to LoRA. For the third and fourth attempts it does not say which weights were held. The paper calls the table a history of the experiments [Bumgardner et al. 2026, Table in III-C Four-Phase Curriculum Learning, ‘III-C 4 Phase 4: Raw Narrative Fine-Tunin…], and it does not say whether other settings changed on the way. The final version, for example, used a learning rate 40 times lower than in the third stage [Bumgardner et al. 2026, III-C Four-Phase Curriculum Learning, ‘III-C 4 Phase 4: Raw Narrative Fine-Tuning’]. Whether the first four used it too is not stated. Each attempt was made once.

> **Calculation.** What the two measures added in Table III: Penalty alone: 0.304 − 0.297 = 0.007; Fixed connection, with penalty: 0.418 − 0.304 = 0.114

**To remember.** Hold one thing fixed at a time. If two measures are added together and the score recovers, repeat the training with each of them alone.

### Four statements about one stage

The same paper describes the effect of the last stage in further places, and the values differ.

**Figure 3.** One paper reports the last stage as a loss and as a gain. Each line leads from the macro F1 before the last stage to that after it. *Try:* change to the five attempts. *Simplified:* the paper itself gives the values of the first and the third line as a pair. The two lines marked “our pair” were put together by us from Tables II and III.

Figure 3 shows four pairs of values. Two of them stand in the paper as pairs. For a version called V1, in which the visual connection was not fixed, the text says that the F1 fell from 0.423 to 0.399 [Bumgardner et al. 2026, IV-C Main Results, ‘IV-C 2 Per-Phase Progression’], a loss of 0.024. For the final version, the table for the full validation set [Bumgardner et al. 2026, Table in IV-C Main Results, ‘IV-C 2 Per-Phase Progression’] shows a small gain, from 0.422 [Bumgardner et al. 2026, Table in IV-C Main Results, ‘IV-C 2 Per-Phase Progression’] to 0.429 [Bumgardner et al. 2026, Table in IV-C Main Results, ‘IV-C 2 Per-Phase Progression’]. We formed the other two pairs from the best values in the histories of the two stages. The third stage reached 0.446. Compared with this, the final version lost 0.028 and the first attempt 0.149 .

> **Calculation.** Changes of the macro F1 in the last stage of Ker-VLJEPA: Text, without protection: 0.399 − 0.423 = −0.024; Table V, final setting: 0.429 − 0.422 = +0.007; Tables II and III, final setting: 0.418 − 0.446 = −0.028; Tables II and III, without protection: 0.297 − 0.446 = −0.149

The paper does not say that the attempts began from the state with 0.446, so the loss of 0.149 is our combination and not a result of the paper. We also take V1 for the first attempt, for which the table gives 0.297. This is not certain, because the discussion uses the same name for an earlier state of the system [Bumgardner et al. 2026, VI-A Recall-Precision Trade-off].

The paper does not explain the differences. The values in the histories may come from a part of the validation set, or from another way of generating the text. This is a guess. What can be said is limited. The text reports a lower F1 after the unprotected stage, and the table shows its best value far below that of the final version. The size of the loss is unknown. Whether the protected stage loses or gains a little cannot be decided.

**To remember.** Before you quote a loss, check that both values come from the same cases, the same number of cases, and the same way of generating the reports.

### Loss or changed task

There is a second difficulty. The third stage writes only positive findings, and the fourth writes complete reports. The authors themselves note under one of their tables that a direct comparison reflects the different task and is no regression [Bumgardner et al. 2026, Table in V-D Component Ablation]. If a model is asked for another kind of text, its F1 may change although it has forgotten nothing.

The same problem arises outside this paper. Three further cases show what forgetting can look like.

- **Search for a scan.** CT-CLIP matches scans with reports. When it was trained further to name findings, it named them better. Its ability to find the scan that belongs to a report became substantially lower [Hamamci et al. 2024b, Retrieving relevant cases with CT-CLIP], and the authors expected this from a training for one task [Hamamci et al. 2024b, Retrieving relevant cases with CT-CLIP]. Both tasks were tested before and after, so this is forgetting in the proper sense.
- **Following requests.** LLaVA-Med was made from LLaVA for medical images. In its first stage only the projector was trained [Li et al. 2023c, Section 4 Adapting Multimodal Conversational Models to the Biomedical Domain, ‘Stage 1: B…], on captions. A judge model scored its answers relative to those of GPT-4, on 143 questions of conversation and 50 requests for a description [Li et al. 2023c, Table 1]. After this stage the score over all of them was 23.3, below the 36.1 of LLaVA [Li et al. 2023c, Table 1], and after the second stage, with varied requests, up to 50.2 [Li et al. 2023c, Table 1]. The weights of the language model had not changed in the first stage. It nevertheless no longer followed varied requests [Li et al. 2023c, Section 5.1 Biomedical Visual Chatbot]. A probable reason, in our view, is that the new visual tokens led it to captions.
- **Knowledge.** In VILA, a model for photographs, the accuracy on MMLU fell from 46.0 to 28.8% [Lin et al. 2023b, Table 3] after training on short captions, and only to 40.7% [Lin et al. 2023b, Table 3] after training on pages in which text and images alternate. The authors suspect the short and simple captions [Lin et al. 2023b, Section 3.2 Interleaved Visual Language Corpus Helps Pre-training, ‘Interleaved data is e…] as the cause.

Lecture 3.2 §3 adds MedGemma 1.5, which lost general knowledge, medical models that often missed a prescribed form, and RadFM, which scored zero on questions after a training on descriptions. Photon shows, in the same way as LLaVA-Med, that a frozen language model gives no complete protection. After its encoder had been trained, the answers no longer fitted the questions (see Lecture 3.2 §5).

**The question about the pericardium.** After three passes over its 2,200 reports, the hospital asks its system: “Is there a pericardial effusion?”. The system answers with a complete report, which mentions the effusion in the sixth sentence. The program that scores the answers searches for “yes” or “no” and counts a mistake. Has the system forgotten the finding, or only the form? The report shows that the finding is still there. The hospital should therefore count two numbers: how many answers have the requested form, and how many have the right content, whatever their form.

**To remember.** Test the old task and the new one before and after each stage, with unchanged questions. Count separately whether the form was kept and whether the content is right, since the two call for different remedies.

## 4. Remedies

**In short.** Four measures protect old abilities. Old data can be mixed in, parts can be held fixed, changes can be made costly by a penalty, and the weights before and after a stage can be averaged. Each holds something else fixed. Mixing in old data is the plainest of them, and small amounts were enough in studies on text. On CT, old data were used, and no training without them is reported. A fixed encoder, a penalty, and a fixed visual connection beside a penalty were each compared once with a training without them.

### What each measure holds fixed

| Measure                            | What is held fixed                     | What it needs                      | Evidence for CT                                                                           |
|:-----------------------------------|:---------------------------------------|:-----------------------------------|:------------------------------------------------------------------------------------------|
| Old data in the mixture (*replay*) | the behaviour on the old examples      | the old data, and additional steps | used by RadSight, no training without it is reported                                      |
| Fixed parts                        | the weights of these parts, completely | nothing                            | Ker-VLJEPA, together with a penalty (§3). U-VLM with a fixed encoder (see Lecture 3.2 §5) |
| Penalty on changes                 | the weights, approximately             | a copy of the old weights          | Ker-VLJEPA, with a gain of 0.007 for the penalty alone                                    |
| Average of old and new weights     | a point between two models             | both models                        | we found no test in a model for CT reports                                                |

A fifth measure limits how far the probabilities of the next word may move from those of the old model. It is used in training with rewards and is treated in Lecture 4.2.

**To remember.** Choose the measure by what you have. With access to the old data, begin with replay. With only the old weights, fix parts of the model or use a penalty.

### Old data

Replay is the plainest remedy. If a task remains in the training data, the loss still demands it. New examples of the same kind can serve as well. LLaVA-Med learned to follow requests again from varied medical requests, which were not its old data. In VILA, for the model trained on pages, adding instructions without images brought the accuracy on MMLU to 51.4% [Lin et al. 2023b, Table 4]. This is on a level with the 51.2% [Lin et al. 2023b, Table 4] of the original language model trained on the same instructions.

How much old data is needed? Two studies on text give surprisingly small numbers.

- A model that had learned 50 tasks was taught new ones, with or without old examples of the 50. The test used further tasks that it had never practised [Scialom et al. 2022, Section 3.2 Continual-T0 (CT0)] and could solve before. Without old examples it forgot [Scialom et al. 2022, Section 4.1 Learning a New Task at a time]. With 0.25% of the old examples it was almost stable, and with 1% it stayed the same [Scialom et al. 2022, Section 4.1 Learning a New Task at a time].
- A language model was trained further on a new collection of texts, and a part of the new text was replaced by old text. A share of 1% already reduced the forgetting clearly [Ibrahim et al. 2024, Section 6.2 The Effect of Replay, ‘Validation Loss Comparison’], up to 10% cost little, and with 50% the model learned the new text less well [Ibrahim et al. 2024, Section 6.2 The Effect of Replay, ‘Validation Loss Comparison’].

The two percentages do not mean the same. In the first study, 1% is a part of the old collection [Scialom et al. 2022, Section 3.2 Continual-T0 (CT0)], 1,000 of the 100,000 examples of each task. With 50 tasks this can be many examples beside a small new task. In the second study, 1% is the share in the new training. RadSight counts in the first way, and its 10 and 20% became half of the mixture (§2).

Which old examples should be kept? We found no test of this for CT. A sensible rule follows from the purpose. Every ability that has to survive needs examples, and an ability that nobody needs can be left out. For yes-or-no questions, both answers should occur, since a model that practises only one of them may learn to give it always. RadSight balances its old yes-or-no questions on diseases so that each disease is present as often as absent [Liu et al. 2026a, C.4 Training Details].

The systems for CT use replay without having tested it. The authors of RadSight name the prevention of forgetting [Liu et al. 2026a, C.4 Training Details] as their aim and report no training without old data. A related measure changes the requests and not the images. For ClinFusion, a general medical model that also reads CT, 21,000 forms of requests were applied to the existing examples [Yuan et al. 2026b, Section 4.3 Data Curation], so that the model would go on following instructions.

**To remember.** State whether a percentage of old data refers to the old collection or to the new mixture. Begin with a small share, and raise it only if the test of the old abilities shows a loss.

### Fixed parts and penalties

A part that is not trained cannot change. LoRA uses this idea by design. The protection is limited, however, to the part itself. LLaVA-Med and Photon showed in §3 that a fixed language model can behave differently if the parts before it change.

A penalty is weaker. It adds a term to the loss that grows as the weights move away from their old values. The term acts like a spring [Kirkpatrick et al. 2016, Section 2 Elastic weight consolidation] that pulls each weight back. In the original method, called elastic weight consolidation (EWC), the spring is stiffer for weights that matter for the old task [Kirkpatrick et al. 2016, Section 2 Elastic weight consolidation]. Ker-VLJEPA uses the name EWC, but its formula pulls all weights of LoRA with the same strength [Bumgardner et al. 2026, III-C Four-Phase Curriculum Learning, ‘III-C 4 Phase 4: Raw Narrative Fine-Tuning’]. It is therefore a simpler method than the original one. Its result says little about what the original method would do for CT.

**To remember.** Fixing a part protects its weights completely, but not every ability of the system. Test the old abilities all the same, because the inputs of the part can change.

### Averages of two models

If a model was trained further, its weights and those of its predecessor can be averaged. For a model that sorts photographs, the average of both was right in 86.8% of the images of the usual kind, and the model after ordinary further training in 86.2% [Wortsman et al. 2021, Table 2]. On images of another kind, the average was 4 to 6 percentage points better than earlier methods [Wortsman et al. 2021, Abstract]. It costs no additional training [Wortsman et al. 2021, Abstract]. The method requires that both models have the same structure.

For CT reports we found no test. The further training of CT-CLIP in §3 is described as a modification of this method [Hamamci et al. 2024b, Finetuning CT-CLIP for multi-abnormality detection]. Its description speaks of the prompts and the loss, and an average of weights is not mentioned.

**To remember.** Keep the weights from before every stage. An average of old and new weights then needs no further training, only the scoring of a few mixtures on validation cases. For CT reports it is an attempt, since the evidence comes from photographs.

#### The penalty as a formula (research level)

Let $\theta$ be the trained weights and $\theta^{*}$ their values at the end of the previous stage. With a penalty, the loss of the new stage becomes

$$
\mathcal{L} = \mathcal{L}_{\text{new}} + \lambda \sum_i F_i\,(\theta_i - \theta_i^{*})^2.
$$

The number $\lambda$ sets the strength of the penalty, and $F_i$ the stiffness of the spring for weight $i$. In the original method, $F_i$ is estimated from the old data. It is large if a small change of the weight would change the old answers strongly. In Ker-VLJEPA all $F_i$ equal 1 and $\lambda$ is 100 [Bumgardner et al. 2026, III-C Four-Phase Curriculum Learning, ‘III-C 4 Phase 4: Raw Narrative Fine-Tuning’].

If $\lambda$ is zero, the stage is unprotected. If it is very large, nothing is learned. Its value has no meaning by itself, since it depends on the sizes of the loss and of the weights. A penalty can also be circumvented. Many small changes, each almost free, can together change the output. The penalty measures the path of the weights and not the behaviour of the model, which is what one wants to preserve.

**To remember.** Report the scores of the old and of the new task for at least three strengths of a penalty. The strongest one keeps the old task best and may learn nothing. A single value of $\lambda$ cannot be transferred to another model.

## 5. The effect of the order

**In short.** In the studies on CT reports, the full training in stages beat its alternatives, which were a joint training or one that left stages or tasks out. For one encoder, a training on everything at once was about as good for findings and better in the search for the findings section of a report. A gain by stages can come from the order, from additional data, from the number of times the reports are seen, or from the settings of each stage. To separate them, a joint training needs the same data, the same number of draws from each collection, and comparable settings. We found no study on CT reports that shows all of this. In RadSight, by our calculation, the variants with more stages would also have seen each report more often.

### Four explanations of one gain

Suppose a model trained in stages scores higher than another. Four explanations compete.

1.  **The order.** What was learned first makes the later task easier.
2.  **The data.** The stages brought in examples that the other model never saw.
3.  **The repetitions.** The stages lasted longer, or the reports were seen more often.
4.  **The settings.** Each stage can have its own trained parts and learning rates.

A study that leaves out one stage cannot decide between them, since the model without the stage has lost its data and its steps as well. A joint training on the same data removes the second explanation. To remove the third, the number of steps has to be equal. We add a condition that is easily overlooked: the number of draws from each collection has to be equal too. The fourth is the hardest to remove, because a joint training has only one set of trained parts at a time. In RadSight’s first stage, the language model was fixed and the projector had a learning rate of 0.001 [Liu et al. 2026a, Table 9], a hundred times its rate in the later stages.

**To remember.** Ask four questions of every statement that a curriculum helps. Was there a joint training? Did it have the same data? Did it draw as many examples from each collection? Did the stages differ in trained parts or learning rates?

### RadSight

RadSight offers the most detailed results. Its authors trained the model without the perception stage, without the diagnosis stage, and without both (Liu et al. 2026a). The macro F1 on CT-RATE was 0.159 without both [Liu et al. 2026a, Table 5], 0.262 with perception only [Liu et al. 2026a, Table 5], 0.324 with diagnosis only [Liu et al. 2026a, Table 5], and 0.365 with both [Liu et al. 2026a, Table 5]. On chest X-rays the order of the four variants was the same, with 0.276 [Liu et al. 2026a, E.1 Ablation Studies], 0.293, 0.346 [Liu et al. 2026a, E.1 Ablation Studies], and 0.360 [Liu et al. 2026a, E.1 Ablation Studies] for an F1 that is averaged over the images. The diagnosis stage contributed more than the perception stage in both.

The gain is large and appears in both kinds of images. What caused it? The removed stages took their data and many of the steps with them. They probably took something else too. If the rule of §2 was applied in the shortened trainings as in the full one, fewer old data meant fewer repetitions of the reports. In the last stage, each report would have been seen 2.0 times without both stages, 2.5 times with perception, 3.3 times with diagnosis, and 5.8 times with both . This is our calculation and not a finding. It assumes that the rule and the shares of old data were left unchanged, and that the stage of reports followed in all four trainings. The paper states neither. For the second, its appendix gives a hint, since it speaks of a direct step to the reports from the first stage [Liu et al. 2026a, E.1 Ablation Studies].

> **Calculation.** Times each report is seen, if the rule was used unchanged: Neither stage: no old data, two passes, 2.0; Perception only: 0.456 million old, 2 × 0.456 ÷ 0.363 = 2.5; Diagnosis only: 0.600 million old, 2 × 0.600 ÷ 0.363 = 3.3; Both: 5.8

**Figure 4.** The variants with a higher F1 would also have seen the reports more often in the last stage. The four trainings of RadSight and its joint training, with the macro F1 on CT-RATE. *Try:* change to the number of times each report is seen in the last stage. The joint training has no last stage and therefore no such value. *Simplified:* the repetitions are our calculation. The F1 of the joint training is not given in the text and was calculated from the stated difference.

The two orders in Figure 4 agree. This does not show that the repetitions caused the gain. It shows that the experiment cannot exclude it.

The authors also trained on all tasks at once [Liu et al. 2026a, E.1 Ablation Studies]. The training in stages was better in all ten scores, and by 20.8 for the F1 on CT-RATE [Liu et al. 2026a, E.1 Ablation Studies]. We read this as percentage points, that is as 0.208. The reason is that the same appendix writes a rise from 27.60 to 29.30 as +1.70 [Liu et al. 2026a, E.1 Ablation Studies]. If both comparisons used the same model, the joint training reached about 0.157 . This is no more than the model without perception and diagnosis had reached. The number of steps, the learning rate, and the shares in the joint training are not stated.

> **Calculation.** F1 of the joint run, if the difference means points: 36.5 − 20.8 = 15.7, or 0.157

The low value has a possible explanation that has nothing to do with order. The first and the last stage had two passes, and the two between them one. The reports of the last stage are about 4% of the examples in the four collections, and their draws in this stage are 16% of all draws. Suppose that the joint training drew from the plain pool for as long as the four stages together. It would have had equal data and equal steps. By our calculation it would nevertheless have seen each of these reports less than half as often as the stages did .

> **Calculation.** Reports of the last stage in a joint run of equal length: Draws of the four stages: 0.846 + 4.560 + 3.912 + 4.224 = 13.54 million; Examples in the four collections: 0.423 + 4.560 + 3.000 + 0.363 = 8.35 million; Joint run: each is drawn 13.54 ÷ 8.35 = 1.6 times; If the first stage had other reports: 1.6 times against 5.8, or 28%; If it had the same, and both copies are kept: 2 × 1.6 = 3.2 times against 2 + 5.8 = 7.8, or 42%; If only one copy is kept: 13.54 ÷ 7.98 = 1.7 times against 7.8, or 22%

How large the difference is depends on whether the reports of the last stage had already been used in the first. The paper does not say this, but its numbers suggest it for CT. Of the 423,000 examples of the first stage, 21.3% are CT scans [Liu et al. 2026a, B.4 Training Data Distribution Details], and of the 363,000 of the last stage 24.9% [Liu et al. 2026a, B.4 Training Data Distribution Details]. Both are about 90,000 scans , probably the same ones. The conclusion holds in either case. A fair joint training would have to draw the reports as often as the stages do.

> **Calculation.** CT scans with reports in the first and the last stage: First: 21.3% of 423,000 = 90,099; Last: 24.9% of 363,000 = 90,387

**To remember.** A joint training on the plain pool puts small collections at a disadvantage. Give it the same number of draws from each collection as the stages had, or a gain by stages may be nothing but more practice on the reports.

### Other studies

| Study                                                      | What was compared                                                                                                             | Joint training? | Same data and steps?                       | Result                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
|:-----------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------|:----------------|:-------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| RadSight, reports (Liu et al. 2026a)                       | four stages with a joint training                                                                                             | yes             | not stated                                 | macro F1 higher by 0.208 with stages, as we read it                                                                                                                                                                                                                                                                                                                                                                                                                |
| MedVL-SAM2, reports (Xing et al. 2026)                     | several stages with all parts trained at once from the start [Xing et al. 2026, VI-B Impact of Multi-Stage Training Strategy] | yes             | not stated                                 | BLEU-1 41.9 with stages [Xing et al. 2026, Table in VI-B Impact of Multi-Stage Training Strategy], 38.6 without [Xing et al. 2026, Table in VI-B Impact of Multi-Stage Training Strategy]. No score of findings                                                                                                                                                                                                                                                    |
| U-VLM, reports (Shi et al. 2026)                           | with and without outlines or diseases                                                                                         | no              | no                                         | macro F1 0.415 with both [Shi et al. 2026, Section 3.2 Results], 0.292 without outlines, 0.238 without diseases [Shi et al. 2026, Section 3.2 Results]                                                                                                                                                                                                                                                                                                             |
| VividMed, reports on CT and X-rays (Luo et al. 2024)       | with and without the tasks that ask for positions [Luo et al. 2024, Section 4.5 Ablation Studies]                             | no              | other data, steps not stated               | macro F1 on CT-RATE 0.312 with, 0.264 without [Luo et al. 2024, Table 3]                                                                                                                                                                                                                                                                                                                                                                                           |
| Merlin, encoder for abdominal CT (Blankemeier et al. 2024) | diagnosis codes first and then reports, or both at once                                                                       | yes             | same collections, steps not stated         | F1 0.741 at once [Blankemeier et al. 2024, Section 2.1 Zero-shot Findings Classification], 0.735 in stages [Blankemeier et al. 2024, Section 2.1 Zero-shot Findings Classification], intervals overlap. Right findings section found first among 64: 0.696 at once [Blankemeier et al. 2024, Table 9], 0.561 in stages [Blankemeier et al. 2024, Table 9]. Right impression: 0.253 [Blankemeier et al. 2024, Table 9] and 0.228 [Blankemeier et al. 2024, Table 9] |
| Hulu-Med, general medical model (Jiang et al. 2025)        | two-dimensional images before volumes, or mixed                                                                               | yes             | not stated                                 | stages better [Jiang et al. 2025, Figure in Competing Interests Statement], shown in a figure only                                                                                                                                                                                                                                                                                                                                                                 |
| OmniCT, questions (Lin et al. 2026a)                       | mixture of slices and volumes with volumes only                                                                               | not applicable  | more data in the mixture, steps not stated | accuracy on CT-RATE 86.6% with both [Lin et al. 2026a, Table 15] and 86.6% with volumes only [Lin et al. 2026a, Table 15]                                                                                                                                                                                                                                                                                                                                          |
| UniReason-Med, questions (Chen et al. 2026b)               | mixtures, not stages                                                                                                          | not applicable  | same steps, other data                     | accuracy on volumes 70.2% with two-dimensional images and volumes [Chen et al. 2026b, Table 1], 61.2% with volumes only [Chen et al. 2026b, Table 1]                                                                                                                                                                                                                                                                                                               |

For reports and questions on CT, the table lists the comparisons with a joint training or a mixture that we found in the held papers. It adds one for an encoder, and two studies that leave stages or tasks out. In U-VLM, the omitted stage took its data and its steps with it. In VividMed, tasks were removed, and the paper does not say how the training was arranged without them. These two studies therefore cannot speak for the order. Stages of encoders that learn without reports are treated in Lecture 1.2 §6, and further stages with LoRA in Lecture 3.2 §4.

The two studies on CT reports with a joint training favour the stages, and neither states the steps of the joint training. MedVL-SAM2 gives only scores of wording. The study on the Merlin model speaks against them. It trained an encoder with diagnosis codes and reports of the same scans. The two ways were close when findings had to be named, and the joint training was far better when the right findings section had to be found. For the impression it was only slightly better. The table gives no interval for either. Its authors conclude that the joint training is better [Blankemeier et al. 2024, Section 3 Discussion]. The second stage still contained the task of the first with a low weight [Blankemeier et al. 2024, Section 4.2 Vision-Language-EHR Model], so the two ways were not strictly separated. The studies on CT thus do not agree, and they concern different tasks.

That data and length of training change together is sometimes said openly. The authors of VoxForge, an encoder trained on MRI and then on CT, write that both effects are mixed [Anirudh and Thiagarajan 2026, A.4 Pretraining-stage ablation] in the comparison of their stages.

The last two rows ask a different question: do slices or other two-dimensional images help a model that has to read volumes? OmniCT gained little or nothing on volumes when all data were used. With a quarter of the data, one of its three tests rose from 65.8% [Lin et al. 2026a, Table 15] to 69.9% [Lin et al. 2026a, Table 15]. UniReason-Med gained 9 percentage points on average over five kinds of question. Most of this came from one kind, the phase of the contrast agent, with 60.2 instead of 31.6% [Chen et al. 2026b, Table 1]. For abnormalities the values were almost equal, 63.6 and 63.5%. This study is the most careful about steps. All mixtures were trained with the same number of updates [Chen et al. 2026b, Section 4.2 Training Setup, ‘Stage 1: Supervised Fine-Tuning (SFT)’]. The training on volumes alone repeated its 50,000 examples [Chen et al. 2026b, Section 4.2 Training Setup, ‘Stage 1: Supervised Fine-Tuning (SFT)’] 4.4 times as often as the mixture did, if the mixture was drawn in proportion to the sizes . Here the model with fewer repetitions was better. More repetitions are therefore no safe explanation of a gain either. Different examples can be worth more than repeated ones.

> **Calculation.** Repetitions of the 3D examples in UniReason-Med: Joint, if drawn in proportion: 50 of 220 draws; 3D only: all draws. 220 ÷ 50 = 4.4 times as many

In Ker-VLJEPA, the length of the training may also be mixed with another effect. In its third stage, the best F1 was 0.446 with a “warm” start, against 0.427 with new weights [Bumgardner et al. 2026, Table in IV-C Main Results, ‘IV-C 3 Warm Bridge Effectiveness’]. The warm start took its weights, including those of LoRA, from an earlier run of the same stage [Bumgardner et al. 2026, Figure 2]. These weights had therefore passed through the stage once before. The authors see the advantage in the trained start. In our reading, it may be the longer training itself. The paper does not state the length of the earlier run, and it shows no training with new weights that lasted as long as both runs together. A better second stage with new weights in the third gained nothing, with 0.424.

**To remember.** Read “stages helped” as a statement about a whole recipe. Before you copy the order, look for a comparison in which only the order was changed. We found none on CT.

### A fair test

What would a test look like that isolates the order? It needs three variants, each with the same draws from each collection, the same trained parts, and the same number of steps.

- **Stages.** The collections in the planned order, with or without old data.
- **Joint.** All collections from the first to the last step, with the shares that give the same number of draws for each.
- **Earlier stages exchanged.** The same stages in another order, with the reports still last. If the reports came first, a loss could also arise because later stages overwrite them.

If the joint training is as good as the stages, the order is not needed. If the exchanged order is as good, “from easy to hard” is not the reason. Each variant needs its own search for the learning rate, and at least three repetitions. What counts as equally good has to be set beforehand. With three repetitions and a spread of 0.015, a true difference of 0.03 is found in only about half of such tests by our calculation. One difficulty remains. In stages, the reports come last, and the final state is fitted to them. A joint training can be given a short last part on reports alone, and this is again a stage. The question is then no longer whether stages are needed, but how many.

We found no such test for CT reports. What would it cost? With three learning rates for each variant, and two further repetitions with the best one, 15 trainings are needed. If each is as long as a training of the hospital in §6, which we estimate at 12 hours, they occupy one GPU with 48 GB for about 8 days . The time for the encoder and for reading the scans comes in addition.

> **Calculation.** Trainings of a fair test: Three variants, three rates each: 9; The best rate of each with two further seeds: 6; 15 × 12.3 hours = 184 hours, or 7.7 days

**To remember.** Before you add a third or fourth stage, compare it with a mixture that has the same draws. The mixture is simpler, and every task is practised until the last step.

## 6. A recipe for a small group

**In short.** A hospital with a few thousand reports needs few stages. It starts from a system that already reads CT, trains with a small share of old examples, and scores every ability that it wants to keep. All old examples together may supply less than 1% of the loss if their answers are short, so this has to be checked. Most of these steps are our advice and were not tested on CT.

### The plan of the hospital

**2,200 reports, one GPU with 48 GB.** The hospital follows the order of Lecture 3.2 §6: the projector first, then LoRA with rank 16, compared with a frozen system trained for as long. This needs about 23 GB for one scan at a time. The present lecture adds the question of the data.

*Before the training.* The hospital writes down what must survive: reports that name the findings, and answers to yes-or-no questions. For each it prepares a test on its 400 validation scans, and it scores the system before any training.

*The data of both trainings.* The training of the projector alone and the later one with LoRA use the same mixture of reports and questions. In LLaVA-Med, a first stage on captions alone was enough to lose the answers to other requests, although only the projector was trained (§3).

*The mixture.* For each training it plans three passes over its own reports, which are 6,600 draws. To these it adds old examples, questions on public chest CTs, until they make up 20% of all draws. This gives 1,650 old examples and 8,250 draws in all . The old examples come on top, so each own report is still seen three times in a training. After both trainings it has been seen six times. If the hospital kept 8,250 draws and gave half of them to old examples, each own report would be seen 1.9 times .

> **Calculation.** The hospital’s mixture: Own reports: 3 passes × 2,200 = 6,600 draws, 80% of all; All draws: 6,600 ÷ 0.8 = 8,250. Old examples: 1,650

> **Calculation.** The same number of draws with half old data: 0.5 × 8,250 ÷ 2,200 = 1.9 times

*The loss.* The 1,650 old answers have about 5 tokens each, and the 6,600 reports about 250. Averaged over tokens, the old examples supply 0.5% of the loss . The hospital therefore lets its program average within each answer. The old examples then have the weight of 20% that was planned.

> **Calculation.** Loss of the old examples in the hospital’s mixture: 1,650 short answers × 5 tokens = 8,250; 6,600 reports × 250 tokens = 1,650,000; 8,250 ÷ 1,658,250 = 0.5%

*The time.* Each old example brings a whole scan, so every training takes a quarter longer than with the reports alone. The language model of the example has 8 billion parameters. It needs 244 trillion operations to read one scan with all 13,824 visual tokens (see Lecture 2.4 §2). By our count, a step of training with recomputation needs about three times as many, because the forward pass is calculated twice and the backward pass is added. This holds while the original weights of the language model are fixed, as in both trainings here. The part of the attention needs four times as many. For the L40S with 48 GB, the data sheet gives 733 trillion operations per second [NVIDIA L40S GPU, NVIDIA L40S GPU] for models with many zero weights, and half of this for others. If 40% of the half is reached, as Lecture 2.4 assumes for reading a scan, one draw takes about 5 seconds and one training 12 hours . The whole plan of Lecture 3.2 §6 consists of 11 trainings if only the best learning rate of each system is repeated with further seeds, and then takes about 6 days . If only 24% is reached in place of 40%, the share that Lecture 2.4 §3 derives from a measurement, one training takes about 20 hours. The encoder, the reading of the files, and the scoring after each pass are not included. With compressed visual tokens the time would be shorter.

> **Calculation.** Time of one training of the hospital, language model only: For one scan, trillion operations: weights 3 × 193.9, attention 4 × 50.6, together 784; Speed: 40% of 366.5 trillion per second = 147; 784 ÷ 147 = 5.3 seconds for each draw; 8,250 draws: 12 hours

> **Calculation.** Trainings of the whole plan: Projector alone: 1; LoRA and the frozen system, three rates each: 6; The best rate of each with two further seeds: 4; 11 × 12.3 hours = 135 hours, or 5.6 days

*After each pass.* It scores reports and questions on the validation scans. The state for the final test has to be good in both.

The numbers in this plan are of different kinds. The draws and the shares of the loss are calculated, and the time is estimated. The three passes and the 20% are starting values of ours. We found no study on CT reports that tested them. Three passes were best in the small search on questions about CT slices (§2). The test after each pass shows whether fewer are enough. The 20% are more than the studies on text needed. In one of the two, however, the old text replaced new text (§4), and here it is added. We choose more because 10% of the draws would be only about 730 old examples for all kinds of questions.

**To remember.** Count all trainings of a plan before you begin, with the search for the learning rate and the repetitions. A single training may take half a day and the plan a week.

### Advice and its basis

| Advice                                                                                                  | Basis                                                                                                                             |
|:--------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------|
| Start from a system trained on CT                                                                       | our judgement, as in Lecture 3.2 §6                                                                                               |
| Few stages: projector, then projector and LoRA on one mixture                                           | our judgement. No held study shows that more stages help a CT model by their order (§5)                                           |
| Keep some examples of every ability that has to survive                                                 | measured on text (§4). On CT it is used and was not tested alone                                                                  |
| In a model with a separate visual connection, fix it if the last stage contains mostly normal sentences | one model, one training for each setting, together with a penalty (§3)                                                            |
| Remove or reduce standard negative sentences in the training text                                       | two models, in both together with other changes. In Astra the gain was clear on CT-RATE and small on three other collections (§2) |
| Do not reuse one share for another size of collection                                                   | follows from the calculation (§2)                                                                                                 |

If the old data cannot be obtained, because the maker of the system does not publish them, two ways remain. The hospital can let the old system answer questions on its own scans and use these answers as old examples. The errors of the old system are then learned again. Or it can keep more parts fixed. Both should be followed by the test of the old abilities.

What would change this advice? With several collections of a million examples, as in RadSight, more stages may be practical, if only because each needs other settings. If the hospital needs only reports, the old questions can be left out, and the plan becomes that of Lecture 3.2.

**To remember.** Begin with one mixture and few stages. Add a stage or a penalty only when a test has shown what the simple plan loses.

### What to look for when an ability is lost

| Observation                                                 | Probable cause                                                   | Next step                                                                              |
|:------------------------------------------------------------|:-----------------------------------------------------------------|:---------------------------------------------------------------------------------------|
| Questions are answered with complete reports                | no questions in the last stage, or too small a share of the loss | add old questions, average the loss within each answer                                 |
| All reports become alike and normal                         | normal sentences dominate the training                           | reduce them, fix the visual connection, test with exchanged scans (see Lecture 1.3 §7) |
| Reports good on training scans and poor on validation scans | reports seen too often                                           | fewer passes, more different examples                                                  |
| Own reports still sound like the public ones                | too few draws of the own reports                                 | calculate the times seen, raise their share                                            |
| The F1 falls when the kind of report changes                | another task, and perhaps no loss                                | score the old kind of report with the old request                                      |

The first two rows are supported by the cases of §2 and §3. The others are general experience with training.

**To remember.** Look at twenty answers before you change the training. The form of the errors usually tells which row applies.

## 7. Summary

A stage of a training is a choice of trained parts, data, and steps. CT systems combine these choices in many ways. They do so to protect a good part from the noise of a new one, to use data without reports, to put easy tasks first, or to save memory.

In a mixture, the share of a collection must not be confused with the number of passes over it. The number of times an example is seen is the share times the draws, divided by the size of the collection. In the last stage of RadSight, which has two passes, this gives, by our calculation, 5.8 for each report and 0.2 for an old example of the perception stage. The number of tokens in the answers matters as well. If the loss is averaged over tokens, a collection of short answers can be half of the examples and only about 2% of the loss, if every token has about the same loss.

A later stage can destroy earlier abilities. In chest CT, CT-CLIP became much worse at finding the scan that belongs to a report after it had been trained further to name findings. The case followed in most detail is the last stage of Ker-VLJEPA. Its paper reports a lower F1 after the unprotected stage, but the size of the loss cannot be determined from its values, and the task had changed as well. With a fixed visual connection and a penalty together, the F1 stayed near its earlier value. The penalty alone gained almost nothing, and the fixed connection alone was not tested.

In the four studies on CT reports in §5, the full training in stages did better than its alternatives, which were a joint training or one that left stages or tasks out. For the encoder of Merlin, a joint training was about as good for findings and much better in the search for the findings section of a report. None of these studies shows what the order alone contributes. On CT reports, the stages also differed from their alternatives in data or steps, or the paper does not state them. In RadSight, by our calculation, the variants with a higher F1 would also have seen each report more often.

For a small group, we recommend few stages, a mixture that keeps an example of every ability, and a test of each ability after each stage.

**To remember.** Decide what a training must not destroy before you decide how many stages it has. The first decision determines the tests and the old data, and both have to be ready before the first step.

## 8. Open questions

We searched the held papers. The following questions remained open. Other publications may have answered them.

- **Does the order of the stages help a CT report model?** The missing experiment is described in §5. It needs a joint training with the same draws from each collection, and it could be made with a small model and the public CT-RATE data.
- **How much old data does a CT model need?** RadSight used 10 and 20% of its earlier collections and no other values. On text, 1% or less went a long way (§4).
- **How often can a report be seen before a model learns it by heart?** The answer probably depends on the trained parts. We found no study on CT reports that varies the number of repetitions while everything else stays the same. For questions on CT slices, DeepTumorVQA did this with one to four passes (§2).
- **What do CT report models forget in general?** We found no CT report model with a test of general knowledge before and after its training, and none with a rate of justified refusals. NV-Reason-CT was trained with examples of requests to decline [Myronenko et al. 2026, Section 4.2 Data Curation], and we found no score for this in its paper.
- **Would fixing the visual connection have been enough in Ker-VLJEPA?** One further training would answer this.
- **How should a model in use be trained further when a hospital buys a new scanner?** This is also a new stage, with its own danger of forgetting the old scanners. We found no study on it for CT reports.

**To remember.** If you look for a project, begin with the third question. The reports of CT-RATE are public, and one training that is scored after each pass already gives a first curve. The question about the order needs 15 trainings (§5).

## 9. Check yourself

**Explain**

1.  Which three decisions define a stage?
2.  Name two reasons for training in stages. How could each be tested?
3.  Why can a set of reports be seen 5.8 times in a stage with two passes?
4.  In LLaVA-Med the language model was frozen in the first stage. Why could the system nevertheless stop following requests?
5.  (Research) What does the penalty on changes of the weights hold fixed, and what does it not hold fixed?

**Estimate**

6.  A stage draws 30,000 examples. A collection of 1,500 CT reports has a share of 20%. How often is each report seen?
7.  RadSight’s last stage is repeated with twice as many old examples and the same rule of repetition. How often is each report seen in two passes?
8.  A mixture contains 70 reports with 200 tokens for every 30 short answers with 10 tokens. The loss is averaged over tokens. Which share of the loss do the short answers have?
9.  (Research) Stage A has 10,000 examples and two passes. Stage B has 40,000 other examples and one pass. A joint training draws as many examples from the plain pool. How often is each example of A seen in it?

**Diagnose**

10. After a last stage on complete reports, the F1 of a model falls from 0.42 to 0.40. Before this stage it wrote only positive findings. Has it forgotten something?
11. A paper reports that three stages beat a joint training on the same data for the same number of steps. The last stage used a small set of reports. What do you ask?
12. A model trained on reports and questions in equal numbers answers questions with whole reports. Where do you look first?

**Decide**

13. The hospital of §6 obtains 5,000 further reports from a partner. It can add them to the mixture or train on them in a stage before its own reports. Which do you try first?
14. A colleague wants to add a penalty and a fixed visual connection at once, because Ker-VLJEPA did so. What do you suggest?
15. The hospital can store 1,650 old examples. It is offered reports in the old style, questions about the presence of a finding, of which nine in ten have the answer “no”, and tasks on positions, which nobody in the hospital uses. Which does it keep?
16. (Research) You want to know whether the order of property, diagnosis, and report helps. Which three trainings do you make, and what has to be equal in them?

Answers

1.  The parts that are trained, the data, and the number of steps (§1).
2.  For example protection from noise and more data. For the first, compare a training with and without the stage in which the projector is trained alone, with equal numbers of steps. For the second, compare the stage with a mixture that contains the same additional data (§1, §5).
3.  The two passes refer to the whole mixture. The reports were repeated until they made up half of it. A set of 363,000 reports was drawn 2.112 million times (§2).
4.  The projector was trained on captions only. It probably learned to deliver vectors that lead the fixed language model to a caption, whatever is asked (§3).
5.  It keeps the weights near their old values. It does not hold the answers of the model fixed. Many small changes that cost little can together change the answers (§4).
6.  0.2 × 30,000 ÷ 1,500 = 4 times (§2).
7.  The old examples are 2.112 million, and the reports are repeated to the same number. In two passes they are drawn 4.224 million times, so each is seen 11.6 times. More protection of the old abilities also means more repetition of the reports (§2).
8.  30 × 10 = 300 tokens against 70 × 200 = 14,000. The share is 300 ÷ 14,300 = 2% (§2).
9.  2 × 10,000 + 40,000 = 60,000 draws from 50,000 examples. Each example is seen 1.2 times, those of A too, instead of twice (§5).
10. This cannot be decided from the F1. The task has changed, since complete reports contain other sentences. Ask the model for positive findings again, with the old request, and compare on the same cases. A difference of 0.02 in one training may also be chance (§3).
11. How often the reports were drawn in both trainings. In a joint training on the plain pool, the small set is seen less often, although data and steps are equal. Also whether the learning rate was searched for both (§5).
12. At the share of the loss. Reports have many more tokens, so that questions may count for a few per cent only. Then at the form of the requests, which should differ clearly between the two tasks (§2, §6).
13. The mixture. It is simpler, and nothing from the partner can be forgotten. Its shares should be chosen so that the own reports are seen as often as before. A stage before the own reports is the alternative, if the style of the partner shows in the reports. Both are judged on the validation cases of the hospital (§5, §6).
14. To train without either measure first and to test the old abilities. If there is a loss, fix the connection alone, and add the penalty only in a further training. In Ker-VLJEPA the penalty alone gained 0.007, and nobody can say from its table whether the penalty is needed beside the fixed connection (§3).
15. The questions, because the radiologists use them, but with as many examples of “yes” as of “no”. Otherwise the system may learn to answer “no” without looking. The tasks on positions can be left out. Reports in the old style work against the aim, since the hospital wants its own style. The ability to name findings is practised with its own reports and is tested before and after the training (§4, §6).
16. The stages in the planned order, the same stages with property and diagnosis exchanged and the reports still last, and one mixture of all three collections from the first to the last step. Equal have to be the number of draws from each collection, the trained parts, and the number of steps. The learning rate has to be searched for each with the same effort. Each training is repeated with at least three seeds, and all abilities are scored at the end (§5).

## 10. Limits of the evidence

- **Calculated by us.** The 5.8 repetitions follow from the numbers of the RadSight paper and from our reading of its rule. The repetitions in its shortened trainings and in a joint training rest on further assumptions that the paper does not state: that nothing else was changed, and that the stage of reports always followed. The comparison with a joint training was calculated with and without a common set of reports in the first and the last stage. The time of a training in §5 and §6 is an estimate for the language model alone, with all visual tokens of the scan and without the scoring.
- **Measured once.** Every comparison of stages on CT in this lecture rests on one training for each variant, as far as the papers say. In the tables used here, only Merlin and Astra give intervals, and these describe the choice of the test cases and not the chance in the training.
- **Selected on the reported cases.** In Ker-VLJEPA the best state of each stage was chosen on the validation set on which the results are given. The values are therefore somewhat too high, and its attempts are not equally long.
- **Tested by the authors.** All results on RadSight, Ker-VLJEPA, U-VLM, VividMed, MedVL-SAM2, Astra, Merlin, Hulu-Med, OmniCT, and UniReason-Med were published by the makers of the models. The recommended recipe is always their own.
- **Transferred from text or photographs.** The small shares of old data that suffice, the average of two models, and the loss of knowledge measured with MMLU come from other fields.

The lecture leaves out penalties on the output and training with rewards, which belong to Lecture 4.2. The choice of the trained part of the language model, its memory, and the learning rates are treated in Lecture 3.2.

Table of evidence

| Result                                                                                                          | Source                                          | Kind of evidence                                     | Cases and conditions                                                                                      |
|:----------------------------------------------------------------------------------------------------------------|:------------------------------------------------|:-----------------------------------------------------|:----------------------------------------------------------------------------------------------------------|
| Each report seen about 5.8 times in the last stage                                                              | our calculation from (Liu et al. 2026a)         | calculated                                           | last stage, two passes, models with 4 and 8 billion parameters, 363,000 X-ray images and CT scans         |
| Macro F1 0.159, 0.262, 0.324, and 0.365                                                                         | (Liu et al. 2026a)                              | preprint, single trainings                           | CT-RATE, 18 findings, reports generated without or with two stages                                        |
| Macro F1 higher by 0.208 than in joint training, as we read it                                                  | (Liu et al. 2026a)                              | preprint, single trainings, steps not stated         | CT-RATE, other scores as well                                                                             |
| Macro F1 0.274 to 0.418 in five attempts                                                                        | (Bumgardner et al. 2026)                        | preprint, single trainings, best state on validation | CT-RATE, number of cases not stated for this table                                                        |
| Macro F1 0.422 and 0.429                                                                                        | (Bumgardner et al. 2026)                        | preprint, single training                            | 2,984 validation volumes of CT-RATE                                                                       |
| Macro F1 0.304 and 0.427 with positive findings only                                                            | (Bumgardner et al. 2026)                        | preprint, single trainings, best state on validation | CT-RATE                                                                                                   |
| Micro F1 0.446 and 0.487, further collections with smaller gains                                                | (Wang et al. 2026b)                             | preprint, single trainings, intervals over cases     | four collections, three of the chest and one of the abdomen                                               |
| BLEU-1 38.6 and 41.9                                                                                            | (Xing et al. 2026)                              | preprint, single trainings, wording only             | CT-RATE                                                                                                   |
| Macro F1 0.415, 0.292, and 0.238                                                                                | (Shi et al. 2026)                               | preprint, single trainings                           | CT-RATE, language model with 0.1 billion parameters                                                       |
| Macro F1 0.264 and 0.312                                                                                        | (Luo et al. 2024)                               | preprint, single trainings                           | CT-RATE, 1,560 test cases, without and with tasks on positions                                            |
| F1 0.735 in stages and 0.741 at once                                                                            | (Blankemeier et al. 2024)                       | intervals over cases                                 | encoder, average over 30 findings on abdominal CT, found with text prompts and not read from reports      |
| Right findings section first among 64 in 0.561 in stages and 0.696 at once, right impression in 0.228 and 0.253 | (Blankemeier et al. 2024)                       | single trainings, no interval in the table           | the same encoder, search from scan to text                                                                |
| Accuracy 61.2, 64.8, 66.3, and 65.9% after one to four passes                                                   | (Chen et al. 2026a)                             | preprint, single trainings, validation cases         | questions on CT slices, mostly on organs and tumours of the abdomen                                       |
| Accuracy 61.2 and 70.2%                                                                                         | (Chen et al. 2026b)                             | preprint, equal numbers of steps                     | questions on volumes, language model trained only, mean over five kinds, for abnormalities 63.5 and 63.6% |
| Score 36.1, 23.3, and 50.2                                                                                      | (Li et al. 2023c)                               | judged by a language model                           | 193 questions on medical images                                                                           |
| MMLU 46.0, 28.8, 40.7, and 51.4%                                                                                | (Lin et al. 2023b)                              | general model                                        | questions without images, 7 billion parameters                                                            |
| Old data of 0.25 to 1% suffice                                                                                  | (Scialom et al. 2022) and (Ibrahim et al. 2024) | text                                                 | two meanings of the percentage, see §4                                                                    |

**To remember.** If you cite a gain by stages, name what the comparison was and whether its steps are known. Without this, a reader cannot know whether the order, the data, or the longer training is meant.

## Further reading

- Liu et al. (2026): *RadSight*, four stages with old data, and the numbers for the main calculation (Liu et al. 2026a).
- Bumgardner et al. (2026): *Ker-VLJEPA*. Its Table III and §IV-C show both the loss in a last stage and the contradictions (Bumgardner et al. 2026).
- Shi et al. (2026): *U-VLM*, stages for an encoder and trainings without each of them (Shi et al. 2026).
- Wang et al. (2026): *Astra*, on reports rewritten in one form (Wang et al. 2026b).
- Blankemeier et al. (2024): *Merlin*, stages against joint training for an encoder, with intervals (Blankemeier et al. 2024).
- Chen et al. (2026): *UniReason-Med*, mixtures with equal numbers of steps (Chen et al. 2026b).
- Kirkpatrick et al. (2016): the original elastic weight consolidation (Kirkpatrick et al. 2016).
- Scialom et al. (2022): how few old examples keep old tasks alive (Scialom et al. 2022).
- Ibrahim et al. (2024): old data in the further training of language models, with several shares (Ibrahim et al. 2024).
- Lin et al. (2023): *VILA*, on the loss of knowledge and its repair (Lin et al. 2023b).

## References

- Anirudh and Thiagarajan 2026. VoxForge: A Unified Foundation Model for Dense 3D Features Across MRI, CT and PET. https://arxiv.org/abs/2611.25309
- Blankemeier et al. 2024. Merlin: A Computed Tomography Vision-Language Foundation Model and Dataset. https://arxiv.org/abs/2406.06512
- Bumgardner et al. 2026. Curriculum-Driven 3D CT Report Generation via Language-Free Visual Grafting and Zone-Constrained Compression. https://arxiv.org/abs/2603.23308
- Chen et al. 2026a. DeepTumorVQA: A Hierarchical 3D CT Benchmark for Stage-Wise Evaluation of Medical VLMs and Tool-Augmented Agents. https://arxiv.org/abs/2605.09679
- Chen et al. 2026b. UniReason-Med: A Shared Grounded Reasoning Interface for 2D-to-3D Transfer in Medical VQA. https://arxiv.org/abs/2606.11740
- Hamamci et al. 2024b. Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography. https://arxiv.org/abs/2403.17834
- Ibrahim et al. 2024. Simple and Scalable Strategies to Continually Pre-train Large Language Models. https://arxiv.org/abs/2403.08763
- Jiang et al. 2025. Hulu-Med: A Transparent Generalist Model towards Holistic Medical Vision-Language Understanding. https://arxiv.org/abs/2510.08668
- Karamcheti et al. 2024. Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models. https://arxiv.org/abs/2402.07865
- Kirkpatrick et al. 2016. Overcoming catastrophic forgetting in neural networks. https://arxiv.org/abs/1612.00796
- Li et al. 2023c. LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine in One Day. https://arxiv.org/abs/2306.00890
- Lin et al. 2023b. VILA: On Pre-training for Visual Language Models. https://arxiv.org/abs/2312.07533
- Lin et al. 2026a. OmniCT: Towards a Unified Slice-Volume LVLM for Comprehensive CT Analysis. https://arxiv.org/abs/2602.16110
- Liu et al. 2023a. Visual Instruction Tuning. https://arxiv.org/abs/2304.08485
- Liu et al. 2026a. RadSight: Towards Perceptually Reliable Multimodal Radiology Image Understanding. https://arxiv.org/abs/2607.22293
- Luo et al. 2024. VividMed: Vision Language Model with Versatile Visual Grounding for Medicine. https://arxiv.org/abs/2410.12694
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- NVIDIA L40S GPU. NVIDIA L40S GPU. https://www.nvidia.com/en-us/data-center/l40s/
- Scialom et al. 2022. Fine-tuned Language Models are Continual Learners. https://arxiv.org/abs/2205.12393
- Sellergren et al. 2025. MedGemma Technical Report. https://arxiv.org/abs/2507.05201
- Shi et al. 2026. U-VLM: Hierarchical Vision Language Modeling for Report Generation. https://arxiv.org/abs/2603.00479
- Tong et al. 2024. Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs. https://arxiv.org/abs/2406.16860
- Wang et al. 2026b. Astra: a generalizable report generation foundation model for 3D computed tomography. https://arxiv.org/abs/2605.31437
- Wortsman et al. 2021. Robust fine-tuning of zero-shot models. https://arxiv.org/abs/2109.01903
- Xing et al. 2026. MedVL-SAM2: A unified 3D medical vision-language model for multimodal reasoning and prompt-driven segmentation. https://arxiv.org/abs/2601.09879
- Yuan et al. 2026b. ClinFusion: A Vision-Centric Multimodal LLM System for Holistic Medical Understanding. https://arxiv.org/abs/2607.24743
