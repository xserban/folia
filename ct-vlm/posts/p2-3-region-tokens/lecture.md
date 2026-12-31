# Region Tokens and Tests of Image Dependence

Source: https://xserban.github.io/folia/ct-vlm/posts/p2-3-region-tokens/ · Version 0.26 (2026-12-28) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Liu et al. 2026b, Table 2], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how visual tokens are formed for single organs, and how one tests whether a statement of a model depends on the scan. The lecture assumes Lecture 1.1 on the scan and its tokens, Lecture 1.3 on scores, and Lecture 2.1 on the number of tokens.*

## Introduction

A sentence in a report can be correct for the wrong reason. A model that writes “coronary artery calcification” may have recognised the calcium in the scan. It may also have learned that this sentence is common in its training reports. On a patient with calcium, both models are right, and no comparison with the radiologist’s report separates them. The difference appears in the next patient, whose arteries are free of calcium.

Accuracy counts how often a statement is correct. *Dependence on the image* describes whether the statement would change if the image were different. The two can differ widely. In one study, two models, the first of them made by its authors, recognised the findings of chest CT about equally well, with an AUROC of 0.821 [Liu et al. 2026b, Table 2] and 0.808 [Liu et al. 2026b, Table 2]. When the organ of a finding was erased from the scan, the first gave up 31% of its correct statements and the second 60%, each after subtraction of what an unrelated erasure had caused (Liu et al. 2026b).

This lecture connects two subjects. The first is a design. A *region token* is a visual token that stands for one organ, and it promises that a sentence on the heart is taken from the heart. The second is a group of tests, which examine whether such a promise holds. The design cannot replace the tests, because a language model that receives a token for the heart is free to ignore it.

**Running example.** The constructed scan of the series shows a nodule of 6 mm in the right lower lobe, a small effusion beside the left lung, a calcium deposit in a coronary artery, and a little fluid around the heart (see Lecture 1.1 §1). Its report should contain one sentence for each. Each sentence can fail in its own way: the nodule through its size, the effusion through its side, the calcium through habit, and the fluid around the heart because it is rare.

Two real systems accompany the example. CT-CHAT reads a scan through 256 learned queries [Hamamci et al. 2024b, Developing the CT-CHAT model], none of which is tied to an organ. NV-Reason-CT passes all 13,824 tokens to the language model [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface]. Both were examined by the tests of §4.

**Outline.** The background explains dependence, organ masks, and the idea of changing one thing at a time. §1 separates the failures of the example. §2 describes tokens for organs, and §3 the program that has to find the organs. §4 is the centre of the lecture. It follows one test in detail, the erasure of an organ, and calculates what remains after the effect of the edit itself has been subtracted. §5 asks whether a model can be trained to depend on the image, and §6 combines the tests into a proposal.

**To remember.** Accuracy and dependence on the image are two measurements. A paper that reports only the first has not shown that its model reads the organ it writes about.

## Background

**In short.** A correct sentence in a report can come from the finding itself, from knowledge of likely text, or from another sign in the image. A single report does not show which. A test of dependence therefore changes one thing in the input and compares the outputs. The outlines of organs that such tests need come from programs, and their average quality does not show how good they are in severe disease.

### Dependence on the image

A language model writes a report token by token, and each token is chosen from a probability that depends on the visual tokens and on the text so far. The two sources can be exchanged for each other to some degree. If the text so far says “the coronary arteries show”, the training reports alone make some continuations likely. This knowledge of likely text is called the *language prior*. It is useful, because it makes the sentences well formed, and it is harmful when it supplies a finding.

A second source of correct sentences is the scan itself, read at the wrong place. Fluid beside a lung compresses the lung [Wang et al. 2026f, A.3 Medical Reasoning Question Type]. A model that recognises the compressed lung can state the effusion without having used the fluid. We call such a sign a *co-occurring sign*. It depends on the image, but not on the evidence that a reader would expect.

In research on explanations, an account of a decision is called faithful if it reflects the way in which the model reached its prediction [Jacovi and Goldberg 2020, Section 1 Introduction]. It is called plausible if it convinces a human reader [Jacovi and Goldberg 2020, Section 2 Faithfulness vs. Plausibility]. A fluent report is plausible. Whether it is faithful has to be tested.

**To remember.** Before you trust a correct sentence, ask which of three sources it may come from: the finding itself, the language prior, or a co-occurring sign.

### Changing one thing

Dependence cannot be read from a single output. It requires a second input that differs in one respect, a counterfactual. The question is then whether the output changed as it should. If the heart is erased from a scan, a statement on the coronary arteries should no longer be made with confidence, and a statement on the lungs should stay.

Two outputs can be compared in two ways. A *score*, such as the probability of the answer “yes”, shows small changes. A *statement*, which is made when the probability exceeds a threshold, shows only whether the model changed its answer. The tests of §4 use both, and the difference matters there.

**To remember.** A test of dependence changes one thing in the input, states beforehand what should follow, and compares the outputs. Looking at one report, however fluent, cannot replace it.

### Organ masks

A segmentation mask assigns every voxel to an organ. For whole data sets, masks come from programs. The most widely used one, TotalSegmentator, was developed and tested with 1,204 CT examinations and outlines 104 structures [Wasserthal et al. 2022, Materials and Methods]. On its own test set of 65 patients [Wasserthal et al. 2022, 2.2. Data Annotation], which included cases with major diseases [Wasserthal et al. 2022, Results], the overlap with the reference, measured by the Dice coefficient, was 0.943 [Wasserthal et al. 2022, Results]. This is an average over all structures. It does not say how good the outline of a lung with severe disease is, and §3 returns to this point.

**To remember.** Do not read a Dice coefficient averaged over all structures as the quality of one outline. Ask for the value of the organ that you need, in patients with severe disease.

## 1. Three sentences and three failures

**In short.** A missing nodule, an effusion on the wrong side, and a calcification written from habit look alike in a list of errors. They have different causes. Finer tokens help the first, training that rewards the correct side the second, and neither of them the third. A usual accuracy score hardly separates the third from a correct reading of the scan.

### Size, side, and habit

The four findings of the constructed scan can be sorted by the reason for which a sentence about them fails.

- **Size.** The nodule fills 2.8% of one token of 16 mm (see Lecture 1.1 §6). If the encoder does not mark this token, no later part of the model can restore the nodule. The report omits it, or states it without having seen it. The remedy lies in the input: finer voxels, smaller patches, and less averaging (see Lecture 2.1 §6).
- **Side.** The effusion is large enough for many tokens. The report can still place it on the right, because the match of scan and text rewards the correct side only weakly. Lecture 2.2 describes what has been measured on this, and which training steps raised the score for the side.
- **Habit.** The calcium is visible, and the sentence is true. It may still have been written because it is frequent. A language model that read the reports of the 3,039 stored validation volumes of CT-RATE found coronary calcification in 620 of them [Wang et al. 2026a, Table 10], or 20% [Calculation: Coronary calcification in the validation volumes: 620 ÷ 3,039 = 20.4%].

The fluid around the heart is the reverse of the third case. It was found in 214 of the same volumes [Wang et al. 2026a, Table 10], or 7%, so that habit suggests its absence. A model that follows the prior writes “no pericardial effusion” and is right in 93% of the scans. Habit thus produces both kinds of error: common findings that are not there, and rare ones that are overlooked.

> **Calculation.** Pericardial effusion in the validation volumes: 214 ÷ 3,039 = 7.0%

**To remember.** Name the failure before you choose the remedy. More tokens cannot correct a sentence that was written without looking at them.

### What accuracy measures

Suppose that a program answers “yes” to the question on coronary calcification for every scan. Its F1 on the validation volumes is 0.34. The program reached this value without opening a scan (see Lecture 1.3 §3).

> **Calculation.** F1 of “yes” for every scan: 620 of 3,039 scans have the finding, all are found; 2 × 620 ÷ (620 + 3,039) = 0.34

The same can be observed in real models. A study asked five of them about 18 findings on CT-RATE, first with the patient’s own scan and then with the scan of another patient, while the reference stayed the same (Wang et al. 2026h). The macro F1 of CT-CHAT fell only from 0.314 to 0.267 [Wang et al. 2026h, Table 12], and that of HuluMed-7B, a model that did better on the correct scan, from 0.463 to 0.270 [Wang et al. 2026h, Table 12]. With the wrong patient’s scan, 85% and 58% of the F1 remained. The answer “yes” to every question reaches 0.310 in the same study [Wang et al. 2026h, E.3 Additional Analysis of Diagnostic VQA, ‘E.3.2 How the disease-specific yes/no formula…], nearly as much as CT-CHAT with the correct scan.

> **Calculation.** Share of the F1 that remains with another patient’s scan: CT-CHAT: 0.267 ÷ 0.314 = 85%; HuluMed-7B: 0.270 ÷ 0.463 = 58%

The AUROC tells more here. With the exchanged scan it fell to between 0.514 [Wang et al. 2026h, Table 12] and 0.532 [Wang et al. 2026h, Table 12], close to the 0.5 of guessing, because the scores of the wrong patient no longer order the scans. Every one of the five models therefore uses the image. The authors conclude the same: scores and answers depend on the visual input [Wang et al. 2026h, E.3 Additional Analysis of Diagnostic VQA, ‘E.3.1 Whether VQA captures vision-conditioned…]. What the test leaves open is *which part* of the image they use.

**To remember.** Read an F1 together with the F1 that the same model reaches on another patient’s scan. A score that is reached with the wrong scan as well is no evidence that the model read the scan of this patient.

## 2. Tokens for organs

**In short.** A region token summarises one organ and tells the language model which organ it is. This helps to keep statements on the heart and the lungs apart. If the token of a lung is an average of hundreds of ordinary tokens, it does not make a small nodule easier to see. In published comparisons the gain ranges from none to substantial, and in one study it depended on how the encoder had been trained. Whether region tokens make a model depend more on the image has hardly been measured.

### Designs

The tokens of an encoder with cubic patches cover cubes of equal size, whatever lies in them. A design with regions collects them by organ. Five published systems do this in five ways.

- **An average inside the mask.** MedRegion-CT forms one token for each region [Kyung et al. 2025b, Section 3.2 Mask-Driven Visual Extractor], in all for six regions [Kyung et al. 2025b, Section 3 Method], with both lungs as one region.
- **A second reading at higher resolution.** Reg2RG cuts each region out of the scan and encodes it again, so that finer detail is kept [Chen et al. 2024g, III-B Local Feature Decoupling Strategy]. The mask is encoded as well [Chen et al. 2024g, III-B Local Feature Decoupling Strategy], because a cut-out region no longer shows its size and place.
- **A selection that is added to the whole.** OmniCT selects the tokens of an organ, reduces them to a fixed number [Lin et al. 2026a, Section 2.2 Organ-level Semantic Enhancement], and appends them to the tokens of the whole scan [Lin et al. 2026a, Section 2.2 Organ-level Semantic Enhancement].
- **Learned queries.** ORGANIC-3D has 144 learned vectors, eight for each of 16 organ groups and 16 for the whole scan [Liu et al. 2026b, Section 3.2 ORGANIC-3D encoder, ‘Architecture’]. Each may read every visual token, and a term in the training rewards attention inside the mask of its organ [Liu et al. 2026b, Section 3.2 ORGANIC-3D encoder, ‘Encoder training losses’].
- **A preference in the attention.** FORA, a classifier whose findings are passed to a report writer, lowers the attention score of tokens outside the region of a finding, but keeps them available [Er et al. 2026, Section 4.5 Organ-routed multiple-instance classifier].

The language model also has to know which token stands for which organ. MedRegion-CT marks the places in the prompt with a special token [Kyung et al. 2025b, Section 3.2 Mask-Driven Visual Extractor], and ORGANIC-3D uses a fixed order [Liu et al. 2026b, Section 3.3 ORGANIC-3D VLM, ‘Architecture’]. Reg2RG takes the opposite way. It shuffles the regions, and the model must first name the region that it describes [Chen et al. 2024g, III-D Region-Report Alignment Training Strategy]. This has a benefit for testing, since a wrong name reveals that the token was not understood.

**To remember.** Ask of every design how the language model learns which organ a token stands for. Without an order, a marker, or a name, the model has to recognise the organ from the content of the token, which can fail for organs that lie close together.

### Identity and resolution

The mean over an organ has a price that can be calculated. Suppose that the encoder has marked the token of the nodule clearly, as in Lecture 1.2 §3, and that each region token is a plain mean.

**The nodule in the token of the lung.** We assume a right lung of 2.75 litres, which is a value chosen for this example. It holds 671 tokens of 16 mm. The marked token enters the mean with a weight of 1/671. In the mean over the whole scan its weight is 1/13,824, and in a block of 4 × 4 × 4 neighbouring tokens it is 1/64. The weight in the organ token is thus 21 times larger than in one vector for the whole scan, and about 10 times smaller than in an ordinary block of tokens, which needs no mask. A region that joins both lungs halves the weight again.

> **Calculation.** Weight of the nodule’s token in a mean: 16³ mm³ = 4.096 mL for each token; Block of 4 × 4 × 4 tokens: 1 ÷ 64; Right lung: 2,750 ÷ 4.096 = 671 tokens, 1 ÷ 671; Both lungs: 5,000 ÷ 4.096 = 1,221 tokens, 1 ÷ 1,221; Whole scan: 1 ÷ 13,824

> **Calculation.** Comparison of the weights: Right lung against the scan: 13,824 ÷ 671 = 21; Block against the right lung: 671 ÷ 64 = 10

The token of the lung adds something else. It carries the statement “this is the right lung”. A block of tokens carries a place, from which the organ has to be inferred.

**Figure 1.** One layer of the constructed scan, the ninth from below, with the nodule in token (8, 14, 6). Coloured tokens enter the vector that contains the nodule. The mean over the right lung names the organ but gives the nodule a smaller weight than a block of 64 tokens does. *Try:* compare the four ways of collecting tokens. *Simplified:* the outline of the organs is a drawing, all tokens in a mean have equal weight, and the attention of the queries is constructed.

The authors of MedRegion-CT suspect this effect in their own model. The large airways were the only region in which it was not the best, and they attribute this to a thin structure being easily lost in the average [Kyung et al. 2025b, Section 3 Region-level Performance]. The attribution is their interpretation and was not tested.

Two of the designs can escape the calculation. Learned queries need not weigh all tokens equally, and eight queries can divide a lung among them. A second reading at higher resolution gives new detail, at the price of further runs of the encoder. The gain then comes from the finer input and not from the organ as such. The remedy for small findings therefore remains the one of Lecture 2.1 §6.

**To remember.** A region token that is a mean gives identity and not resolution. For a small nodule, look first at the voxel, the patch, and the number of tokens that are averaged.

### Measured gains

Three papers compare the accuracy of a model with and without its region tokens. In each case the authors tested their own system, and none reports repeated training runs.

| Study and data                                                                         | Comparison                                                             | Without                                                                                             | With                                                                                                |
|:---------------------------------------------------------------------------------------|:-----------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------|
| MedRegion-CT, 1,551 chest scans                                                        | CRG, a score calculated from the findings read out of the reports      | 0.361 [Kyung et al. 2025b, Table 2]                                                                 | 0.370 [Kyung et al. 2025b, Table 2]                                                                 |
|                                                                                        | GREEN                                                                  | 0.393                                                                                               | 0.394                                                                                               |
| the same, 500 scans of another hospital                                                | CRG                                                                    | 0.365 [Kyung et al. 2025b, Table 2]                                                                 | 0.362 [Kyung et al. 2025b, Table 2]                                                                 |
| Reg2RG, 1,564 chest scans                                                              | F1 over 18 findings, regions added to the whole scan                   | 0.195 [Chen et al. 2024g, Table in IV-D Ablation Study, ‘IV-D 1 Local Feature Decoupling Strategy’] | 0.239 [Chen et al. 2024g, Table in IV-D Ablation Study, ‘IV-D 1 Local Feature Decoupling Strategy’] |
| OmniCT, questions and reports on 3D scans, partly of other body regions than the chest | mean score in per cent, both versions with the module for the position | 63.7 [Lin et al. 2026a, Table 1]                                                                    | 66.2 [Lin et al. 2026a, Table 1]                                                                    |

Four details change how the table is read.

- **The region tokens of MedRegion-CT add little.** All its versions in the table were trained on 30% of the training data [Kyung et al. 2025b, Section 4.3 Ablation Study]. The version “without” is not free of regions either, since it takes its detailed tokens only from inside a mask of the major organs [Kyung et al. 2025b, Section 3.1 Region-based SlowFast Tokenizer, ‘Slow Pathway (Local-Detailed Context)’]. For CRG on the internal scans, the gain in the table is small, but the 95% intervals of the two versions do not overlap [Kyung et al. 2025b, Table 2]. An ordinary encoder without any regions reached a GREEN of 0.401 [Kyung et al. 2025b, Table 2], and the full system, which also receives measurements of the lesions as text, 0.403 [Kyung et al. 2025b, Table 2]. The intervals of all these GREEN values overlap. In CRG, this encoder was clearly behind the full system, with 0.349 against 0.386.
- **MedRegion-CT gains more as a whole system.** With all the training data, the full system reached a GREEN of 0.456 [Kyung et al. 2025b, Table 1], against 0.401 [Kyung et al. 2025b, Table 1] for M3D, the next best model in this score, and these two intervals do not overlap. On the scans of the other hospital they do, with 0.157 [Kyung et al. 2025b, Table 1] against 0.110 for M3D and 0.114 for the next best [Kyung et al. 2025b, Table 1]. A senior resident in radiology, who did not know the source of the reports, gave the full system 6.98 of 10 points and Med3DVLM, the next best in this reading, 4.44 [Kyung et al. 2025b, Section 6 Radiologist Reader Study], on 50 cases of the other hospital. These comparisons do not show what the region tokens contribute.
- **Reg2RG needs the outlines of its regions.** The regions alone were worse than the whole scan, 0.141 against 0.195 [Chen et al. 2024g, Table in IV-D Ablation Study, ‘IV-D 1 Local Feature Decoupling Strategy’]. With their outlines, but still without the whole scan, they reached 0.210 [Chen et al. 2024g, Table in IV-D Ablation Study, ‘IV-D 1 Local Feature Decoupling Strategy’]. The authors explain the difference by size and place, which the cut removes [Chen et al. 2024g, VI Conclusion].
- **OmniCT may gain a part without the organ.** A second table of the paper varies the choice of the region. The plain tokens of an organ gave 62.2, as much as no region tokens [Lin et al. 2026a, Table 12]. Tokens collected from random regions gave 64.2 [Lin et al. 2026a, Table 12], and tokens collected from the organs 66.2. The authors attribute the gain from random regions to repeated visual tokens [Lin et al. 2026a, H.2 Supplementary Ablation]. The table does not separate this cleanly, because its version without region tokens also lacks the module for the position.

A more recent study asked the question about accuracy in its strictest form (Wang et al. 2026h). For each region the language model received *only* the tokens of that region, and everything else stayed the same. In five existing models the macro F1 on CT-RATE changed by between −0.015 and +0.006 [Wang et al. 2026h, Section 3.3 Regional Visual Decomposition]. On abdominal scans of the Merlin data set it fell in all three models tested, by up to 0.053 [Wang et al. 2026h, Section 3.3 Regional Visual Decomposition]. The authors’ own model showed when the step helps. With an encoder that had been aligned with the reports region by region, the F1 on CT-RATE rose from 0.416 to 0.521 [Wang et al. 2026h, Section 4.3 Regional Visual Decomposition with Region-Level Contrastive Pretraining]. With an encoder aligned by whole scans it fell slightly, from 0.469 to 0.460 [Wang et al. 2026h, Section 4.3 Regional Visual Decomposition with Region-Level Contrastive Pretraining]. The two encoders differed in more than this. The first was also trained to outline the organs [Wang et al. 2026h, Appendix C Model Architecture, and Training], and it passed on 32 tokens collected inside each region [Wang et al. 2026h, C.1 Stage I: Visual Encoder Pretraining, ‘Region-level pretraining’]. The second passed on its ordinary tokens [Wang et al. 2026h, C.1 Stage I: Visual Encoder Pretraining, ‘Whole-image pretraining’].

An explanation, which is ours, is that a token cannot be separated by organ afterwards if the encoder has never been asked to keep the organs apart. Self-attention mixes the tokens inside the encoder, and a token at the place of the heart may describe much more than the heart.

All these numbers concern accuracy. For dependence on the image, we found one comparison, and it concerns an encoder. The study on ORGANIC-3D measured how much the AUROC falls when the organ of a finding is erased from the scan, and subtracted the fall after the erasure of an unrelated organ (§4). On CT-RATE the remaining loss was 0.121 with the usual training [Liu et al. 2026b, Table 4], 0.140 with learned queries for the organs [Liu et al. 2026b, Table 4], and 0.135 when each sentence was also compared with the query of its organ [Liu et al. 2026b, Table 4]. Only additional losses, which train with the same kind of erasure, raised it to 0.285 (§5). On the abdominal scans of the Merlin data set, the same four steps gave 0.058, 0.080, 0.094, and 0.213 [Liu et al. 2026b, Table 4]. A separate place for each organ thus changed the dependence of this encoder on the organ only a little on CT-RATE, and somewhat more on the Merlin data.

**To remember.** Ask how the encoder was trained before you expect a gain. In the one study that compared both cases, restricting the tokens to a region helped only after training by region.

## 3. The segmenter

**In short.** Region tokens depend on a program that outlines the organs. If it overlooks a nodule, a system that relies on its lesion outlines will probably overlook it too. If the outline of a lung ends where the fluid begins, the token of the lung does not contain the effusion. We found no measurement of how well organ outlines work in severely diseased lungs.

### Small lesions

MedRegion-CT uses the segmenter twice. It takes the outlines of the organs for its region tokens, and it takes outlines of lesions, from which it calculates volume, diameter, and place and writes them into the prompt as text [Kyung et al. 2025b, Section 3.3 Lesion Attribute Extractor]. Which kinds of lesion can appear there is decided by the segmenter [Kyung et al. 2025b, Section 3.3 Lesion Attribute Extractor].

Its authors report the detection of nodules by size, which few papers do. The table counts patients with nodules in four classes. It does not state the limits of the classes, and the reference itself comes from the segmenter and a program that reads the reports [Kyung et al. 2025b, Table S3].

| Class of size | MedRegion-CT                       | Five other models |
|:--------------|:-----------------------------------|:------------------|
| Small         | 13% [Kyung et al. 2025b, Table S3] | 29% to 37%        |
| Lower middle  | 39% [Kyung et al. 2025b, Table S3] | 29% to 31%        |
| Upper middle  | 49% [Kyung et al. 2025b, Table S3] | 32% to 41%        |
| Large         | 43% [Kyung et al. 2025b, Table S3] | 32% to 43%        |

Two patterns deserve attention. The model with region tokens and lesion outlines is the best in the two middle classes and by far the worst for the smallest nodules. The authors see the main cause in the segmenter, which had missed the nodule in 110 of 160 cases with very small nodules [Kyung et al. 2025b, Section 5 Performance Analysis by Lesion Size], or 69%. The paper does not say how these cases relate to the smallest class of the table. We suppose that the language model takes a prompt without a nodule as the answer “no nodule”.

> **Calculation.** Nodules missed by the segmenter: 110 ÷ 160 = 69%

The second pattern concerns the other five models. Their rates depend on the size less than one would expect, since a small nodule is much harder to see than a large one. RadFM stays between 30% and 35% in all four classes. Even the steepest rise, that of Med3DVLM, only leads from 29% to 43%. This suggests, and it is our reading, that a part of their nodule sentences comes from habit. A model that mentions a nodule in every third report finds a third of the small nodules and a third of the large ones. To test this reading, one would need the share of patients *without* a nodule for whom the models mention one. The paper does not give it. For the same reason, the 13% of MedRegion-CT may partly mean that this model guesses less often.

**To remember.** Ask for detection by size. If the rate is low and nearly the same for small and large nodules, suspect habit, because small ones should be harder to read from the image. Ask also how often a nodule is reported in patients without one.

### Diseased organs

An organ outline can fail in a second way. A lung filled with fluid or inflamed tissue no longer has the low values that mark a lung.

**The effusion and the outline of the lung.** The effusion of the constructed scan is a layer of at most 12 mm between the left lung and the chest wall. If the outline of the lung includes only tissue that contains air, the effusion lies outside it. The mean over the left lung then contains no token that lies in the fluid, except at the border. The model receives a token called “left lung” that may say little about the main finding beside this lung. Only what the encoder has mixed into the tokens of the lung can point to it.

This case occurs in a widely used data set. RadGenome-ChestCT supplies outlines of ten regions for the scans of CT-RATE. The authors of a later method examined them and found that the outline of the pleura is identical to that of the lung and covers only the lung that contains air, so that effusions lie outside both [Li et al. 2026b, Appendix B Method Details, ‘Region masks’]. They added separate outlines of the fluid. This enlarged the region of the pleura in 18.7% of 1,564 validation scans [Li et al. 2026b, Appendix B Method Details, ‘Region cells’]. Reg2RG, which was trained on these regions, could name most of them from their tokens with an F1 of at least 0.96, but lung and pleura only with 0.44 [Chen et al. 2024g, Table in IV-C Quantitative Results, ‘IV-C 3 Region Recognition Results’]. Its authors attribute this to outlines that hardly separate the two [Chen et al. 2024g, IV-C Quantitative Results, ‘IV-C 3 Region Recognition Results’].

How often outlines of the lung fail in severe disease, and what this costs, is hardly documented in the held papers, which are the publications collected for this series. We searched them for segmentation together with words such as failure, error, consolidation, and effusion. We found no Dice coefficient or failure rate for organ outlines in diseased lungs. Two indirect results exist.

- The authors of MedScribe, a system that takes measurements from outlines, flagged the tenth of their test scans with the largest lung volume, 259 scans, as probably outlined wrongly [Orlando et al. 2026, Section 4 Results]. The macro F1 there was 0.234 against 0.323 on all scans [Orlando et al. 2026, Section 4 Results], lower by 28% [Calculation: Loss in the flagged scans: 1 − 0.234 ÷ 0.323 = 28%]. The outlines were not checked. A large lung can also be a sign of disease, for example of emphysema, and such patients may be harder for any model. The result is therefore compatible with a harm from wrong outlines and does not prove it.
- In MedRegion-CT, outlines distorted on purpose lowered CRG from 0.386 to 0.365 when the organs were distorted [Kyung et al. 2025b, Table S5] and to 0.380 when the lesions were [Kyung et al. 2025b, Table S5]. How the distortion was made is not described in the text that we hold.

A comparison of projectors from Lecture 2.1 shows how such cases can disappear from view. It excluded 829 scans in which the segmenter had found less than one litre of lung [Suprijadi et al. 2026, Section 3.1 Datasets]. The rule removes failed outlines. It may also remove patients with severely reduced lungs, and the paper does not say how many of the 829 belong to each group.

**To remember.** Before you trust a region token, look at outlines of the sickest patients. Check in particular whether an effusion belongs to any region at all.

### Masks in training only

A design can avoid the dependence at the time of use. ORGANIC-3D needs no masks and no edited scans when it is applied [Liu et al. 2026b, Section 3.2 ORGANIC-3D encoder, ‘Encoder training losses’]. The outlines only teach the queries where to look, and an error in one training scan is averaged with many correct ones. This does not help against an error that is the same in every scan, such as the outline of the pleura above. Jolia 2 follows the same principle (see Lecture 1.2 §3). A segmenter at the time of use, in contrast, passes each of its errors on to one patient. RADAR+, an encoder that reads each organ inside its mask, shows this in an extreme case, the erasure test of §4. It returns no score if the outline of the organ is lost [Liu et al. 2026b, Section 4.2 Implementation details and baselines, ‘Baselines’].

A middle way keeps the tokens of the whole scan beside the region tokens, as OmniCT and Reg2RG do. A finding outside every mask then still has a path to the language model. Whether the model uses this path is a question for the tests of the next section.

**To remember.** Prefer masks in training to masks at the time of use, provided that the outlines are not wrong in the same way in every scan. Where a mask is needed for each patient, keep tokens of the whole scan as a second path.

Choosing a segmenter

- **Regions.** Does it outline every region that the reports describe, including the pleura and the sac around the heart? CT-RATE is distributed with outlines from TotalSegmentator that contain separate masks for pleural and pericardial effusion [Li et al. 2026b, Appendix B Method Details, ‘Region masks’].
- **Rare anatomy.** Some organs may be displaced or absent. FORA therefore ties 30 of its findings to no region [Er et al. 2026, Section 4.5 Organ-routed multiple-instance classifier], among them a kidney in an unusual place.
- **Size.** An organ much smaller than a token is hardly represented by a region token. In the grid of 16 mm, the thyroid, the oesophagus, and the trachea cover only one to four tokens by at least half [Li et al. 2026b, Appendix B Method Details, ‘Region cells’].
- **Version.** The outlines are part of the input. A change of the program changes the model’s input, so the version belongs in the paper.

**To remember.** Compare the regions that a segmenter outlines with those that your reports describe, and state its version. Another version changes the input of the model.

## 4. Tests by editing the image

**In short.** To find out whether a statement depends on an organ, one erases the organ and looks whether the statement disappears. The erasure itself is unusual and can change the answer. The same is therefore done with an organ that has nothing to do with the finding, and its effect is subtracted. This removes a reaction to the edit only roughly in the share of withdrawn statements, and completely in the AUROC if the scans with and without the finding are edited and all react equally. In one study, seven public models gave up between 11% and 67% of their correct statements on the chest scans of CT-RATE, after subtraction.

### Another scan or no scan

The simplest edit replaces everything. The model receives the scan of another patient, noise, or no image, and its score is compared with the normal run. Chance is then no longer a theoretical value but the score of the same model without the evidence. §1 gave an example, and Lecture 4.4 treats such runs as a part of every evaluation.

A related comparison can be made for reports without running the model again. The finished report is compared with the reference of another patient. If the scan is the only input that differs between patients, both comparisons measure the same chance level. If the system also receives other data of the patient, they can differ. In the study to which most of this section belongs, reports composed from the answers of CT-CHAT had a macro F1 of 0.405 on CT-RATE, of which 0.130 was lost when the report was compared with another patient [Liu et al. 2026b, Table 3]. An F1 of 0.275 can thus be reached without knowledge of the patient. For NV-Reason-CT the values were 0.600 and 0.373 [Liu et al. 2026b, Table 3], which leaves 0.227.

> **Calculation.** F1 of the same report compared with another patient: CT-CHAT: 0.405 − 0.130 = 0.275; NV-Reason-CT: 0.600 − 0.373 = 0.227

Such a result is easily read as more than it is. If the score falls with the scan of another patient, the model uses the image. With noise or no image, the fall can also be a reaction to the unusual input. The fall does not say which part it uses. If the score does not fall, the model may still use the image by another route. ConDiff is an instructive case (Li et al. 2026b). Its report is written from a plan of findings, which a classifier makes from the scan, and from visual tokens. When only these tokens were taken from another patient, 88% of the report sections stayed unchanged [Li et al. 2026b, Appendix E Additional Results, ‘Dependence on the visual prefix’] in the authors’ own test on 200 scans. The image reached the report mainly through the classifier [Li et al. 2026b, Appendix E Additional Results, ‘Dependence on the visual prefix’] (see Lecture 4.4 §6).

**To remember.** Exchange the scan at every entry of the image into the system. A test at one entry shows only what passes there.

### Erasing an organ

A more specific edit removes one organ. The authors of ORGANIC-3D fill the voxels of the organ and a margin of 2 mm with the value of fat or soft tissue, plus noise [Liu et al. 2026b, Section 3.1 Image-text alignment tasks, ‘Organ dependence’]. The model is asked about a finding of this organ before and after. A statement that was correct before and is no longer made afterwards is called *withdrawn* here.

A block of uniform value in the place of both lungs is unlike the scans on which a model was trained. The model may answer “no” merely because the scan is unusual. The authors therefore erase a second, unrelated organ and subtract its effect [Liu et al. 2026b, Section 3.1 Image-text alignment tasks, ‘Organ dependence’]. We call the first the *target organ* and the second the *control organ*.

**The nodule, the lungs, and the liver.** Take 100 scans in which a model correctly states a lung nodule, as it would for the constructed scan. The target organ is the lung, and we choose the liver as the control. The numbers are constructed.

1.  The lungs are erased. The model withdraws 55 of the 100 statements.
2.  The liver is erased instead. The model withdraws 37.
3.  The nodules were still visible in the second case. These 37 withdrawals are thus a reaction to the edit and not to the missing lung.
4.  The difference is 18 [Calculation: Effect of the erased organ: Effect of the edit on the lungs: 55 of 100; Effect of the edit on the liver: 37 of 100; 55 − 37 = 18].

Without the second step, the model seems to have taken more than half of its statements from the lungs. With it, 18 of 100 are left. We call the result the *hit rate of the erasure*. It is the share withdrawn with the target erased minus the share withdrawn with the control erased.

The liver is a convenient control, since it is large, reaches into the scan of the chest with its upper part, and holds no lung nodule. It has one weakness. It touches the diaphragm directly below the right lung. A margin of 2 mm around the liver, or a small error of its outline, reaches into the lowest part of the lung, and a token of 16 mm at the border contains tissue of both. For a nodule close to the diaphragm, the control edit can therefore remove a part of the evidence. The effect of the control is then too large, and the difference too small. The effusion on the left is less affected, because mainly the stomach, and not the liver, lies below the left lung. The paper itself does not say in its main text which control organ was used for which finding.

**To remember.** Report both withdrawal rates and not only their difference. An erased organ says something only in comparison with another erased organ.

### What the subtraction removes

The numbers above come from a constructed model of scores. Each scan receives a score, and the model states a nodule if the score exceeds 1. The score adds up what the model sees: the nodule itself, a sign outside the lungs that accompanies the nodule in 70% of the scans with a nodule and in 10% of those without, and chance. Some models also lower every score when a scan has been edited. Four such models show what the subtraction can do.

| Constructed model                          | Lungs erased | Liver erased | Difference |
|:-------------------------------------------|:-------------|:-------------|:-----------|
| A. reads the nodule                        | 83%          | 0%           | 83%        |
| B. reads mostly the sign outside the lungs | 10%          | 0%           | 10%        |
| C. like B, and reacts to every edit        | 55%          | 37%          | 18%        |
| D. like A, and reacts to every edit        | 99%          | 46%          | 53%        |

A and D depend on the nodule to the same degree, and so do B and C. The subtraction turns 55% into 18% for C, which is much closer to the 10% of B. It is not a complete correction. For D it goes too far. A statement that is withdrawn because of the edit cannot be withdrawn a second time because of the missing lung, so the difference falls from 83% to 53%. If the reaction to both edits is 3 points of the score instead of 1.5, only 7% are left, although model D depends on the nodule as before.

> **Calculation.** Withdrawn statements in the constructed models: Organ: 83.0% − 0.0% = 83.0%; Sign outside: 9.8% − 0.0% = 9.8%; Sign outside, reacts to edits: 54.7% − 36.8% = 17.9%; Organ, reacts to edits: 99.3% − 46.4% = 52.9%

> **Calculation.** Model D with a reaction of 3 instead of 1.5: Withdrawn: 100.0% − 92.8% = 7.2%, with a reaction of 1.5 52.9%

**Figure 2.** Withdrawn statements after the lungs or the liver have been erased, for constructed models. Model C withdraws 55% with the lungs erased and 37% with the liver erased, so 18% are left. *Try:* choose what the model reads, and increase its reaction to any edit. *Simplified:* both edits are assumed to cause the same reaction, and the scores follow bell curves of equal width.

The AUROC behaves differently. It counts how often a scan with a nodule has a higher score than a scan without one. If every scan is edited and every score falls by the same amount, the higher score stays the higher one. A model that reacts to the edit then loses exactly as much AUROC as one that does not: 0.46 for A and for D, 0.06 for B and for C, and nothing when the liver is erased.

> **Calculation.** AUROC lost, all scans edited: Organ, with or without a reaction: 0.961 − 0.500 = 0.461 with the lungs erased, 0.000 with the liver erased; Sign outside, with or without a reaction: 0.839 − 0.777 = 0.062 with the lungs erased, 0.000 with the liver erased

The two measures also differ when the reaction is not equal for both organs. The lungs are larger than the liver, and erasing them changes more of the scan. Suppose that model C reacts more strongly to the empty lungs than to the missing liver, by 2.5 instead of 1.5 points of the score. The difference of the withdrawal rates then rises from 18% to 49%, although the model reads the nodule no better. The loss of AUROC stays 0.06. This loss changes only if the reaction varies from scan to scan. With such a variation the loss is 0.39 instead of 0.46 for model D. The loss can also grow. If only the reaction to the empty lungs varies, with a standard deviation of 2, the loss of model C rises from 0.06 to 0.17 without any more use of the nodule.

> **Calculation.** Model C with a stronger reaction to the erased lungs: Withdrawn: 85.7% − 36.8% = 48.9%, with equal reactions 17.9%; Loss of AUROC: 0.062, with equal reactions 0.062

> **Calculation.** Model D with a reaction that varies from scan to scan: Standard deviation of the reaction: 1; Lungs against liver: 0.894 − 0.500 = 0.394, with a constant reaction 0.461

> **Calculation.** Model C with a reaction that varies only for the erased lungs: Standard deviation of the reaction: 2 for the lungs, 0 for the liver; Lungs against liver: 0.839 − 0.671 = 0.167, with a constant reaction 0.062

In the share of withdrawn statements, the subtraction removes a reaction to the edit only roughly, even if it is equally strong for both organs, whereas in the AUROC a reaction that is the same in every scan, with and without the finding, cancels completely, even if it is stronger for one of the organs. Both measures are therefore reported side by side. The AUROC shows whether the order of the scans depends on the organ, and the withdrawal rate shows what a reader of the reports would notice.

Three limits hold for both measures.

- **Signs inside the target organ.** Erasing the lungs removes the nodule and also every other disease of the lungs. At best, a high value shows that the model reads the lungs, and not that it reads the nodule.
- **Signs outside it.** If a model withdraws nothing, it may still have read the scan, at another place.
- **The meaning of the edited scan.** An erased organ is not a healthy organ [Liu et al. 2026b, Section 2.3 Interventional learning in VLMs]. The correct answer after the edit is “cannot be determined”. Findings defined by the size or shape of an organ, such as an enlarged heart, were left out for this kind of test [Liu et al. 2026b, Section 3.1 Image-text alignment tasks, ‘Organ dependence’].

**To remember.** An erased organ shows at most that the model used this organ. It never shows that the model saw the finding itself.

### Seven public models

The study applied the test to seven public models that answer questions on a scan. A finding counts as stated if the probability of “yes” is at least 0.5 [Liu et al. 2026b, Section 4.2 Implementation details and baselines, ‘Inference’]. On the 3,002 test scans of CT-RATE, the hit rate reached from 11% for CT-CHAT [Liu et al. 2026b, Table 2] to 67% for NV-Reason-CT [Liu et al. 2026b, Table 2]. On abdominal scans of the Merlin data set most models depended far less on the organ. Hulu-Med fell from 60% to 10% [Liu et al. 2026b, Table 2].

**Figure 3.** Accuracy and dependence of nine models, as measured by the authors of ORGANIC-3D. On CT-RATE, the most accurate public model also depends most on the organ. In the middle, models of nearly equal AUROC have hit rates from 31% to 60%. Two models are the authors’ own. In the one with the usual training, the language model learned only from answers and reports. In ORGANIC-3D, it was also trained with this kind of erasure (§5). *Try:* change to the abdominal scans. *Simplified:* one point per model, without intervals, because the paper gives none.

Figure 3 shows that the two measurements are related but do not replace each other. On 464 of the test scans of CT-RATE, those with outlined lesions, the most accurate public model was not the most dependent one. NV-Reason-CT had an AUROC of 0.786 and a hit rate of 65% [Liu et al. 2026b, Table 2], and OmniCT had 0.712 and 69% [Liu et al. 2026b, Table 2]. On CT-RATE, the authors’ own language model with the usual training had a higher AUROC than Hulu-Med and OmniCT and about half of their hit rate. M3D-LaMed, with an AUROC of 0.579 [Liu et al. 2026b, Table 2] close to guessing, still had a hit rate of 40%. A hit rate describes the correct statements of a model and says nothing about how many there are. It also depends on how readily a model says “yes”. If model A stated a nodule from a score of 0 instead of 1, 50% and not 83% of its correct statements would be withdrawn, although its AUROC and its use of the nodule are the same.

These numbers have limits that the paper does not discuss in its main text. They come without intervals and without the number of statements behind each percentage. For the Merlin data, the labels of the test scans were extracted anew from the reports by a language model and confirmed by a second one [Liu et al. 2026b, Section 4.1 Datasets]. The main text does not say whether this was also done for CT-RATE. The same group designed the test and the model that does best in it (§5).

**To remember.** A hit rate needs its AUROC beside it. High dependence with poor accuracy is of no use. High accuracy with a low hit rate is a reason to look at both withdrawal rates and at the loss of AUROC, because a strong reaction to every edit lowers the hit rate as well.

### Erasing a lesion

Erasing a whole lung is a coarse edit. If a radiologist has outlined the lesion, the lesion alone can be removed. The same study replaces it by normal tissue of its organ and makes the same edit at a healthy place of this organ [Liu et al. 2026b, Section 3.1 Image-text alignment tasks, ‘Organ dependence’]. A hit is counted if the first edit lowers the score of the matching sentence more than the second [Liu et al. 2026b, Section 3.4 Alignment metrics]. We expect about 50% from a model that does not see the lesion.

This control is much closer to the target than the liver is to the lung. Both edits have the same size and the same tissue, and no organ is missing from the edited scan. The test also asks the question that matters for the nodule, because the rest of the lung stays as it was.

On 464 chest scans with outlined lesions, public encoders reached from 51% [Liu et al. 2026b, Table 1] to 70% [Liu et al. 2026b, Table 1], and CT-CLIP 56% [Liu et al. 2026b, Table 1]. This share counts how often the score falls more, and not by how much. It is another measure than the hit rate of the erased organ. The test was made for encoders. For the models that answer questions, the main text gives no such result.

**To remember.** Erase the lesion and not the organ wherever outlines of lesions exist. If a scan holds several lesions of the same kind, erase all of them, since the statement otherwise stays correct. The control edit then resembles the target in size, tissue, and place.

### Exchanging the side in the sentence

For the side of a finding, the image can stay as it is. The study takes a sentence with a side, such as “small effusion in the left pleural space”, and a copy in which only the side is exchanged. The model passes if the correct sentence receives the higher score [Liu et al. 2026b, Section 3.1 Image-text alignment tasks, ‘Laterality’]. We call this the *side-swap test*.

The method has two advantages. Nothing in the scan is edited, so that no reaction to an edit has to be subtracted. The two sentences differ in one word, so that size, brightness, and frequency of the finding cancel. One bias survives. A model that always prefers the sentence with “right” is correct for every finding on the right and wrong for every finding on the left. The score is therefore averaged over left and right sentences [Liu et al. 2026b, Section 3.4 Alignment metrics], and such a model receives 50%, whatever the shares of the sides in the test set are.

> **Calculation.** Mean of both sides: Always the sentence with “right”: 100% on the right, 0% on the left; (100 + 0) ÷ 2 = 50%

The test examines the match between a scan and a sentence. It does not show which side a model writes in a report. It also gives a language model the benefit of a hint, since the sentence already names the finding. Lecture 2.2 gives the results for the public encoders, most of which are close to 50%, and describes tests of the side in reports and with mirrored scans.

**To remember.** Test the side with sentence pairs that differ in this one word, in patients with the finding on one side only, and average the left and the right separately before you combine them.

### Matched pairs

A last test compares patients instead of edits. A *matched pair* for an effusion consists of two patients who differ in the effusion and agree in all other labels [Liu et al. 2026b, Section 3.1 Image-text alignment tasks, ‘Clinical finding independence’]. A model that recognises the effusion only from an accompanying disease has nothing to go by, because this disease is present in both patients or in neither. The AUROC calculated on such pairs was lower than the usual one for all public models on CT-RATE, for instance 0.809 instead of 0.863 for NV-Reason-CT and 0.588 instead of 0.675 for CT-CHAT [Liu et al. 2026b, Table 2].

The scans are real, which is the strength of the test. Its weakness is that only labelled findings are matched. Two patients who agree in 17 labels can still differ in age, scanner, and everything that the labels do not name.

**To remember.** Matched pairs reduce the help of other *labelled* findings without any edit, though a finding with the same label can differ in extent. Use them beside an erasure, because the two tests fail in different ways.

### Places of the evidence

Other methods show a place instead of a change. In an occlusion map, a block slides across the image, and the output is recorded at each position [Zeiler and Fergus 2013, Section 4.2 Occlusion Sensitivity]. It is an edit in many small steps. Maps for nine findings of the study above showed that public encoders often depended on places away from the lesion [Liu et al. 2026b, Section 4.6 Qualitative analysis]. These are single examples, and each map was scaled by itself.

A classifier that weighs its tokens by attention can state directly where its evidence lies. The authors of FORA tested whether the strongest point lies in the outlined lesion. For blood clots in the arteries of the lung, which can block the flow of blood through it, this was so in 70% of the cases, or 348 times as often as by chance [Er et al. 2026, Section 2.3 Report supervision yields spatially accurate evidence], though on only 33 scans with clots [Er et al. 2026, Section 4.10 Evaluation of localization]. For masses of the kidney, which can be tumours, it was so in 73%, or 10 times as often (Er et al. 2026). The two rates are nearly equal, and the factors differ by 35. The reason is the chance level [Er et al. 2026, Section 4.10 Evaluation of localization]. A mass fills 7% of the region in which the point may lie, and a clot 0.2%. For the constructed nodule in the right lung the chance level would be 0.004%.

> **Calculation.** Chance level of a hit: Pulmonary emboli: 69.7% ÷ 348 = 0.2%; Kidney masses: 72.8% ÷ 10 = 7.3%

> **Calculation.** Chance level for the constructed nodule: 0.113 mL ÷ 2,750 mL in the right lung; = 0.0041%

**Figure 4.** Hit rates of FORA and their chance levels in five test sets. The length of each line is the factor that the authors report. It is long where the target is small, whatever the hit rate is. *Try:* change the diameter of the constructed nodule, whose chance level is shown below. *Simplified:* the axis is logarithmic, and the chance level of the nodule is the ratio of two volumes.

For chest findings of all kinds, the hit rate was 28% [Er et al. 2026, Section 2.3 Report supervision yields spatially accurate evidence], and it rose from 11% for lesions smaller than 0.5 mL to 42% for those of at least 50 mL [Er et al. 2026, Section 2.3 Report supervision yields spatially accurate evidence]. The constructed nodule, with 0.11 mL, belongs to the smallest class. The authors also state what such maps do not show. They are different from causal dependence, which needs a test by intervention [Er et al. 2026, Section 3 Discussion].

**To remember.** A map of attention shows which place received the most weight, and an edit shows whether the score depends on that place. Compare hit rates only together with their chance levels, and only for targets of similar size.

#### The constructed model in formulas (research level)

The score of a scan is

$$
s = a\,e + b\,z + g\,x + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, 1),
$$

where $e = 1$ if the nodule is present and its organ intact, $z = 1$ if the sign outside the lungs is present, and $x = 1$ if any organ was erased. The weights $a$, $b$, and $g$ describe the model. A and D have $a = 2.5$ and $b = 0$, B and C have $a = 0.5$ and $b = 2.5$. The reaction is $g = -1.5$ for C and D and zero for the others. A nodule is stated if $s \geq 1$.

Erasing the lungs shifts the score of a scan with a nodule by $g - a$, and erasing the liver shifts it by $g$. The noise $\varepsilon$ stays the same, because it stands for all other properties of the same scan. A statement is withdrawn if the score lies between 1 and 1 plus the size of the shift. For a scan whose expected score is $\mu$, the probability of this is

$$
P(\text{withdrawn}) = \frac{\Phi(1 + \Delta - \mu) - \Phi(1 - \mu)}{1 - \Phi(1 - \mu)},
$$

where $\Delta$ is the size of the shift and $\Phi$ the cumulative standard normal distribution. The table averages over the scans with and without the sign, weighted by how many of them were stated at first. The expression is not linear in $\Delta$. This is why the subtraction does not cancel $g$.

The AUROC depends only on differences between scores of scans with and without a nodule. If both are edited, $g$ cancels exactly. If only the scans *with* a nodule were edited, it would not, and the difference for model C would be 0.093 and not 0.062. The main text of the study does not say whether the scans without the finding were edited as well.

> **Calculation.** Only scans with the finding are edited: Sign outside, reacts to edits: 0.839 before; Difference between lungs and liver: 0.093 instead of 0.062

A reaction that varies from scan to scan is modelled by a normally distributed $g$. With a standard deviation of 1, it adds to the noise $\varepsilon$, so that the edited scores have the standard deviation $\sqrt{2}$ and whatever order of the scans is left after an edit becomes weaker.

**To remember.** Look up whether a paper also edited the scans without the finding. If only those with the finding were edited, even a uniform reaction to the edit does not cancel in the AUROC.

## 5. Training for dependence

**In short.** A model can be trained to depend on the organ. In one study, two additional losses and a new report format together raised the share of withdrawn statements on CT-RATE from 31% to 97%, with a better AUROC. The test used the same kind of erased organ as the training. With an erased lesion, which was not part of the training, the encoder of this study led by only a few points.

### An additional loss

Training on reports or on answers rewards the correct word. It does not ask where the word came from, and the authors of ORGANIC-3D say of their usual training loss that it can be met without reading the scan [Liu et al. 2026b, Section 3.3 ORGANIC-3D VLM, ‘Training’]. They therefore train their language model with pairs of scans (Liu et al. 2026b). For the question whether a nodule is present, the correct answer of the constructed scan is “yes”. The additional loss asks three things about the probability of this answer.

1.  It should be clearly higher on the patient’s own scan than on the scan of another patient without a nodule, who agrees in the other labels.
2.  It should be clearly higher on the own scan than on a copy with the lungs erased.
3.  It should be the same on the own scan and on a copy with a control organ erased.

The third demand is the subtraction of §4, moved into training. Without it, the model could learn to answer “no” to every scan that contains an empty block. The loss therefore also penalises the answer “no” when the control organ was erased [Liu et al. 2026b, Section 3.3 ORGANIC-3D VLM, ‘Training’]. The encoder was trained before with related terms (see Lecture 1.2 §3).

**To remember.** A loss for dependence needs a demand for change and a demand for no change. With the first alone, a model can learn to recognise the edit.

### The result and its scope

The comparison that counts keeps the encoder and the language model and changes only the training of the language model. Both versions use the same encoder [Liu et al. 2026b, Section 4.4 VLMs, ‘Improved VLM image-text alignment’], which had itself been trained with erased organs [Liu et al. 2026b, Section 4.2 Implementation details and baselines, ‘Training’]. The starting value of 31% is thus not that of a system without any such training. Three changes were made one after another. The first is a term that directs the attention of the language model to the tokens of the organ. The second is the loss for dependence. The third is a report format that begins with a list of the findings. The paper also names a demand that each report be more likely with its own scan than with another [Liu et al. 2026b, Section 3.3 ORGANIC-3D VLM, ‘Training’], and it does not say in which row of the table this enters.

| Training, each row adds one change | AUROC of the answers                     | AUROC on matched pairs | Loss of AUROC with the organ erased, control subtracted | Hit rate of the erasure              |
|:-----------------------------------|:-----------------------------------------|:-----------------------|:--------------------------------------------------------|:-------------------------------------|
| usual training                     | 0.821, 0.813 [Liu et al. 2026b, Table 4] | 0.761, 0.805           | 0.090, 0.094                                            | 31%, 47% [Liu et al. 2026b, Table 2] |
| \+ term for the attention          | 0.858, 0.868 [Liu et al. 2026b, Table 4] | 0.804, 0.853           | 0.155, 0.151                                            | not given                            |
| \+ loss for dependence             | 0.864, 0.873 [Liu et al. 2026b, Table 4] | 0.821, 0.865           | 0.214, 0.236                                            | not given                            |
| \+ list of the findings first      | 0.863, 0.876 [Liu et al. 2026b, Table 4] | 0.828, 0.860           | 0.281, 0.222                                            | 97%, 96% [Liu et al. 2026b, Table 2] |

In each cell the first value is for CT-RATE and the second for the abdominal scans of the Merlin data set. The table supports three statements.

- **The hit rate rose with all three changes together.** The paper gives it only for the first and the last row, so the share of the loss for dependence is unknown.
- **The accuracy rose mainly with the first change.** The later ones altered the AUROC of the answers by less than 0.01.
- **The loss of AUROC grew at every step only on CT-RATE.** On the abdominal scans the last step lowered it a little. If the erasure reduced the final model to guessing on CT-RATE and the control did nothing, the loss would be 0.363. The model reaches about three quarters of this [Calculation: Largest possible loss of AUROC: From 0.863 down to 0.5: 0.363; 0.281 ÷ 0.363 = 77%].

The rise on matched pairs matters because these pairs contain no edited scan. The training, however, used such pairs too. The same source shows a cost. With the loss for dependence, the macro F1 of the free reports on CT-RATE fell from 0.274 to 0.198. It rose to 0.568 only when the model listed its findings before writing.

**The scope of the result is narrower than the number.** The test erased organs in the same way as the training did. A model can satisfy such a test by learning what an erased organ looks like. Two observations go further.

- **Another filling of the same organ.** The authors filled the organs with the value of water, or with the median of the organ, neither of which was used in training. They report that the encoder and the language model still responded far more strongly than models without the additional losses [Liu et al. 2026b, Section 4.5 Ablation studies, ‘The ORGANIC losses train alignment at no cost in accuracy’]. This speaks against a reaction to one learned value. The numbers stand in a supplement that we do not hold, and the place and the shape of the edit were the same as before.
- **An erased lesion.** The authors call this an edit for which the model was not trained [Liu et al. 2026b, Section 4.3 ORGANIC-3D Encoders, ‘Improved lesion-level alignment’]. They give the result for the encoder and not for the language model.

| Encoder                                                       | Loss of AUROC with the organ erased, control subtracted, CT-RATE | Hits with a lesion erased, chest  | Hits with a tumour erased, abdomen |
|:--------------------------------------------------------------|:-----------------------------------------------------------------|:----------------------------------|:-----------------------------------|
| COLIPRI, the public encoder from which both others started    | 0.105                                                            | 70.1% [Liu et al. 2026b, Table 1] | 64.3%                              |
| the same with the usual training                              | 0.121                                                            | 68.4% [Liu et al. 2026b, Table 1] | 70.1%                              |
| ORGANIC-3D, with queries for the organs and additional losses | 0.285                                                            | 74.9% [Liu et al. 2026b, Table 1] | 70.7%                              |

With the trained edit, ORGANIC-3D stands far above both other encoders. With the erased lesion, it leads the encoder with the usual training by 6.5 points in the chest and by 0.6 points in the abdomen, and the public encoder by 4.8 points in the chest and 6.4 points in the abdomen. The first column cannot be converted into the others. The table therefore raises a suspicion, namely that a part of the large effect belongs to the edit that was practised, but it does not prove it. It does show that an encoder far ahead with an erased organ can lead by only a few points with an erased lesion.

All of this is one study in a preprint. Its authors designed the test, the training, and the model, used the last state of the training without a selection [Liu et al. 2026b, Section 4.2 Implementation details and baselines, ‘Training’], and report neither repeated runs nor intervals. They name as limits the fixed set of organs and findings, and labels that come only from reports [Liu et al. 2026b, Section 5 Conclusion].

**To remember.** Dependence on an organ was trained successfully in one study, which tested with the kind of edit that it had used in training. Before you speak of learned dependence, require a test with an edit that was not trained, best an erased lesion.

### Pairs of reports

Another way leaves the scan as it is and changes the report. In preference optimisation, a model sees two reports for the same scan and learns to prefer the better one. FORA’s authors built the worse report themselves, by leaving out a finding, adding one, or changing its side or size [Er et al. 2026, Section 4.6 Report generation]. On 500 internal validation scans of several body regions [Er et al. 2026, Section 2.4 Concept-guided generation improves CT report completeness], the report writer then left out 41% of those findings of the reference that stood in its plan, instead of 72% [Er et al. 2026, Section 2.4 Concept-guided generation improves CT report completeness]. It also stated more: 7.1 findings for each report instead of 2.8 [Er et al. 2026, Section 2.4 Concept-guided generation improves CT report completeness]. By our calculation, the share of its statements that agreed with the reference fell from about 0.79 to 0.67 , while the F1 rose from 0.385 to 0.592 [Er et al. 2026, Section 2.4 Concept-guided generation improves CT report completeness].

> **Calculation.** Precision from recall and F1: F1 × recall ÷ (2 × recall − F1); Before: 0.385 × 0.255 ÷ (0.510 − 0.385) = 0.79; After: 0.592 × 0.531 ÷ (1.062 − 0.592) = 0.67; From the mean numbers of findings, 9.6 in the reference: 0.255 × 9.6 ÷ 2.8 = 0.87 and 0.531 × 9.6 ÷ 7.1 = 0.72

The two shares are uncertain, because the numbers of findings in the paper give somewhat higher ones, but these fall as well. The writer thus used more of its plan, and more of its statements were not in the reference. The plan was the same in both cases, and the gain does not say whether the writer looks at the scan. Pairs of scans train dependence on the image directly. Pairs of reports do so only if neither the text nor a plan shows which report is better. Lecture 4.2 treats such training in detail.

**To remember.** Ask what differs within a training pair. If only the text differs, the model has to use the scan only where neither the text nor a plan shows which report is better.

#### The loss in detail (research level)

Let $p(V)$ be the probability of the correct answer on the scan $V$. The *margin* $\delta(V') = \log p(V) - \log p(V')$ states how much more likely this answer is on the own scan $V$ than on another scan $V'$. With $\delta = 0$ both are equally likely, and with $\delta = 1$ the answer is 2.7 times as likely on the own scan. For the scan $V_j$ of the matched patient, the copy $V^{t}$ with the target organ erased, and the copy $V^{c}$ with the control organ erased, the loss is

$$
\mathcal{L}_{\mathrm{dep}} = \max\big(0,\, m - \delta(V_j)\big) + \max\big(0,\, m - \delta(V^{t})\big) + \gamma\,\big|\delta(V^{c})\big|,
$$

with $m = 1$ and $\gamma = 0.5$ [Liu et al. 2026b, Section 4.2 Implementation details and baselines, ‘Training’]. The first two terms are hinge losses. They vanish as soon as the margin reaches $m$, so that the model is not pushed to an arbitrary degree. The third term is zero only if the control edit changes nothing.

Suppose that a model answers nearly the same on every scan, with margins of 0.2 for the other patient and 0.1 for the erased lungs, and that it reacts to the erased liver with 0.6. The three terms are 0.80, 0.90, and 0.30, together 2.00. Most of the loss comes from what the model fails to notice, and a smaller part from its reaction to an edit that should not matter.

> **Calculation.** Loss for the example: Other patient: 1 − 0.2 = 0.80; Lungs erased: 1 − 0.1 = 0.90; Liver erased: 0.5 × 0.6 = 0.30; Sum: 2.00

**Figure 5.** The three terms of the loss as functions of the margin. The two hinge terms fall to zero at a margin of 1, and the control term is zero only at a margin of 0. *Try:* move the three margins until the loss vanishes. *Simplified:* one question on one patient, without the usual loss of the language model.

**To remember.** The loss fixes a sufficient difference and not the largest one. A probability 2.7 times as high on the own scan ends the demand.

## 6. A set of tests

**In short.** Each failure needs its own test, and no single number covers them. For a paper on a model for chest CT, we propose tests that answer five questions. Each has been used in at least one published study. One study has a test for each of the five, but no single model in it went through all of them.

### One test for each question

The tests of §4 can be ordered by the question that they answer. The set in this table is our proposal: a test for each of five questions, all for the same model. The second and third row are variants of the first. The study of ORGANIC-3D has a test for each question, but it divides them. The lesion and the side were tested only for encoders, and withdrawn statements only for models that answer questions.

| Question                                      | Test                                                                | Used by                                                                      | What it leaves open                                                                                   |
|:----------------------------------------------|:--------------------------------------------------------------------|:-----------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------|
| Does the score need the patient’s scan?       | the scan of another patient, for every entry of the image           | Wang and colleagues (Wang et al. 2026h), Ker-VLJEPA (Bumgardner et al. 2026) | which part of the scan is used                                                                        |
| The same, without a second run                | the finished report, compared with the reference of another patient | ORGANIC-3D (Liu et al. 2026b)                                                | the same. It equals the first row only if the scan is the one input that differs between the patients |
| Does the writing need one of several entries? | another patient’s scan for this entry alone, the others kept        | ConDiff, for the visual tokens with the plan kept (Li et al. 2026b)          | whether the scan is used through the other entries                                                    |
| Does the statement need its organ?            | target organ erased, minus control organ erased                     | ORGANIC-3D (Liu et al. 2026b)                                                | whether the finding or another sign in the organ is used                                              |
| Does it need the lesion?                      | lesion erased, against the same edit at a healthy place             | ORGANIC-3D, for encoders (Liu et al. 2026b)                                  | by how much the score falls, and findings without an outline                                          |
| Does it use the side?                         | side exchanged in the sentence, left and right separately           | ORGANIC-3D, for encoders (Liu et al. 2026b)                                  | which side is written in a report                                                                     |
| Does it need accompanying findings?           | matched pairs of patients                                           | ORGANIC-3D (Liu et al. 2026b)                                                | differences that no label records                                                                     |

The last four rows rest on this study alone, among the papers that we hold for chest CT. The tests therefore still need to be repeated by a group that does not test its own model.

**To remember.** Choose the test by its question, and write beside the result what this test leaves open. Check also whether all tests were run on the same model.

### Choosing for a finding

The four findings of the constructed scan need different tests.

**Four findings, four tests.** For the *nodule*, the question is whether the model sees it at all. The test is an erased lesion, with the results by size (§3). An erased lung would not be enough, because the lung holds many other signs. For the *effusion*, it is the side, with sentence pairs and a mirrored scan (see Lecture 2.2). For the *calcium*, it is habit. The scan of another patient shows how much of the F1 remains, and an erased heart, compared with an erased control organ, whether the statement depends on this organ. For the *fluid around the heart*, it is the number of cases. If only 7% of the scans have the finding and the model states half of them, 700 scans yield about 25 correct statements, and a withdrawal rate from 25 statements is uncertain by 20 points in each direction if it lies near 50%.

> **Calculation.** Half width of a 95% interval: 100 statements: 1.96 × √(0.5 × 0.5 ÷ 100) = 0.10; 25 statements: 1.96 × √(0.5 × 0.5 ÷ 25) = 0.20

This last point applies to all rates in this lecture. With 100 statements, the 95% interval still reaches 10 points to each side. The difference of two rates on the same scans is usually more precise than one from two separate samples, since the same statements enter both. It can still be less certain than a single rate. It has to be calculated from the statements themselves, for instance with the bootstrap over patients (see Lecture 1.3 §4).

**To remember.** Report a test for each finding, with its number of statements. An average over all findings hides the rare one, for which the test is most uncertain.

### What a paper should state

The following list is also our proposal. It names what we missed when we read the studies of this lecture.

- **The edit:** what fills the erased organ, how wide the margin is, and whether scans without the finding were edited.
- **The control:** which organ was used for which finding, how large it is, and whether it touches the target.
- **Both rates:** the change with the target erased and with the control erased, beside their difference.
- **The basis:** the number of correct statements for each finding, and an interval.
- **The relation to training:** whether the model was trained on the same edit, and the result with one that it had never seen.
- **The outlines:** the program and its version, and the scans in which it failed.
- **The accuracy** of the same model on the same scans.

**To remember.** Compare a paper with this list before you rely on its rate, and note each item that is missing. State the same items for your own test.

## 7. Summary

- **Correct is not the same as dependent.** Two models with an AUROC of 0.821 and 0.808 withdrew 31% and 60% of their correct statements after the organ of the finding had been erased and the control subtracted.
- **Failures have different causes.** A nodule is lost through its size, an effusion is placed on the wrong side, and a calcification may be written from habit. Each needs its own remedy.
- **A part of the F1 remains without the patient’s scan.** CT-CHAT kept 85% of its F1 when it was given the scan of another patient, while its AUROC fell to 0.514.
- **A region token that is a mean gives identity and not resolution.** In the mean over a right lung of 671 tokens, the token of the nodule has a tenth of the weight that it has in a block of 64.
- **The gains of region tokens are mixed.** Restricting five existing models to the tokens of the region changed their F1 on CT-RATE by at most 0.015. In the same study, one model gained 0.105 when its encoder had been trained by region.
- **A region token contains the errors of the segmenter.** MedRegion-CT mentioned a nodule in 13% of the patients of the class with the smallest nodules, less often than the five models with which it was compared. Its authors see the main cause in the segmenter, which had missed the nodule in 110 of 160 cases with very small nodules. In one widely used set of outlines, pleural effusions lie outside both the lung and the pleura.
- **An erased organ needs an erased control.** In the constructed example, 55 withdrawn statements become 18 after the subtraction. A reaction to the edit is removed only roughly in this share, and completely in the AUROC if it is the same in every scan, with and without the finding (§4). What remains shows at most the use of the organ, and not of the finding.
- **Smaller edits give stronger evidence.** An erased lesion, with the same edit at a healthy place as control, comes closest to the question whether the finding was seen. Public encoders scored 51% to 70% on chest lesions, where we expect 50% by chance.
- **Dependence on an organ was trained in one study.** Three changes of the training together raised the hit rate on CT-RATE from 31% to 97%, measured with the kind of edit used in training. With an erased lesion, which was not used in training, the encoder led its counterpart with the usual training by 6.5 points in the chest and 0.6 points in the abdomen.
- **A paper should combine tests.** We propose the exchanged scan, the erased organ, the erased lesion, the exchanged side, and matched pairs, each with its control, its number of cases, and its relation to the training.

## 8. Open questions

- **How good are organ outlines in the sickest lungs?** We found no Dice coefficient or failure rate for lungs with large effusions or consolidation. A set of a few hundred such scans with corrected outlines would answer it, and would show how much of a region token is lost.
- **Does trained dependence survive a new edit?** The edit of ORGANIC-3D’s training filled an organ with one value and noise. With other fillings, water and the median of the organ, both models still responded strongly by the authors’ account (§5). An erased lesion was tested only on the encoder. The same test on the language model, with the number of lesions and an interval, is missing.
- **Which control organ is the best?** One could erase several organs one after another and compare the differences. If they agree, the choice among them does not matter, although all of them can still differ from the target organ, for example in size. For findings close to the diaphragm, a control far from the lungs should be among them.
- **What is the right answer on an edited scan?** The loss of §5 lowers the probability of “yes” when the organ of the finding is erased. If only two answers exist, this raises the probability of “no”, which is not correct either. A model that could say “cannot be determined” would make the test clearer. We found no model for chest CT that was tested for this answer after an erasure.
- **Can dependence be tested in free reports?** The erasure was applied to answers to single questions. In a report, a sentence can also disappear because the text before it has changed.
- **Do region tokens change dependence?** For one encoder, learned queries for the organs changed it only a little on CT-RATE (§2). We found no study that compares one language model with and without region tokens by an erasure. A model could receive a token for each organ and still write from habit.

**To remember.** The first question needs no new model. A few hundred scans of lungs with severe disease and corrected outlines would answer it.

## 9. Check yourself

**Explain**

1.  Why can a model with a high AUROC depend little on the organ of a finding?
2.  Why is a control organ erased, and what does the subtraction remove from a withdrawal rate and from a loss of AUROC?
3.  Why does a region token for the lung not make a small nodule easier to find?

**Estimate**

4.  A model correctly states a pleural effusion in 200 scans. It withdraws 124 statements when the lungs and the pleura are erased, and 82 when the liver is erased. Calculate the hit rate of the erasure. What would you have concluded without the control?
5.  A nodule of 10 mm lies in a right lung of 2.75 litres. How likely is it that a random point of the lung falls into it? The strongest point of a model lies in the nodule in 20% of such cases. By which factor does this exceed chance?
6.  A left lung of 2.25 litres is averaged into one token. How many tokens of 16 mm enter the mean?

**Diagnose**

7.  A model states “coronary artery calcification” correctly in many scans. How do you find out whether it writes the sentence from habit?
8.  A system receives region tokens and measurements of lesions, both made with a segmenter. It reports small nodules less often than the same system without these additions. Where do you look first?
9.  A new model reaches a hit rate of the erasure of 95%. In the appendix you read that erased organs were part of its training. What does the number show, and what do you ask for?

**Decide**

10. You have scans with outlined lesions and time for one test of a nodule detector. Do you erase the lung or the lesion?
11. Your model shall state the side of effusions. Which test do you run first, and how do you report it?

Answers

1.  The AUROC measures whether scans with the finding receive higher scores. A sign elsewhere in the scan or an accompanying disease can achieve this as well (Background and §1).
2.  Any edit can change the answer, because the scan looks unusual. The control measures this reaction. In the share of withdrawn statements, the subtraction removes a reaction to the edit only roughly, even if it is equally strong for both organs, whereas in the AUROC a reaction that is the same in every scan, with and without the finding, cancels completely, even if it is stronger for one of the organs. Neither measure shows which sign inside the organ was used (§4).
3.  The token is a mean of several hundred tokens, and the token of the nodule has a small weight in it. The region token states the organ. The detail has to come from the input (§2).
4.  124 of 200 are 62%, and 82 of 200 are 41%. The hit rate is 21%. Without the control one would have concluded that most of the statements depend on the pleura and the lungs (§4).
5.  The nodule has a volume of 0.52 mL. The chance is 0.52 ÷ 2,750, or 0.019%. The rate of 20% is about 1,050 times as high. The large factor comes from the small target (§4).
6.  2,250 mL ÷ 4.096 mL are 549 tokens (§2).
7.  Give the model the scan of another patient, or patients who agree in all labels except the calcification. Then erase the heart and a control organ. If the statement stays in most cases, it comes from habit or from a sign elsewhere (§1 and §4).
8.  At the segmenter. A nodule that it misses has no measurement, and the language model may take it as absent. Compare the outlines with the reference for the small nodules (§3).
9.  It shows that the model reacts to the edit that it was trained on. Ask for the rate with an edit that was not used in training, best an erased lesion, and for the rate with a control organ (§5).
10. The lesion. The control edit at a healthy place of the lung then has the same size and tissue, and other diseases of the lung stay in the scan (§4).
11. Pairs of sentences that differ only in the side, or mirrored scans if the model writes reports. Use patients with an effusion on one side only. Report left and right separately before the average, with the number of effusions on each side (§4, and Lecture 2.2).

## 10. Limits of the evidence

The conclusions of this lecture rest on three kinds of evidence.

- **Calculated.** The weights of the nodule’s token and the chance levels follow from volumes, of which those of the lungs were chosen by us. The table of constructed models shows how the subtraction works. It does not describe any real model, and its weights are ours.
- **Measured by the authors of a model.** This holds for nearly all numbers on region tokens, erasure, and training. Most of the papers are preprints of 2026. A large part of the lecture rests on a single one, that on ORGANIC-3D, whose authors made the test, the labels of at least one of the test sets, and the best model.
- **Not measured.** The quality of organ outlines in severely diseased lungs, and trained dependence under an erased lesion in a language model. We searched the held papers by words such as segmentation failure, erasure, occlusion, counterfactual, shuffled image, and abstain. A study outside this collection would not have been found.

The reference for nearly all results is the written report. A finding that the radiologist did not mention counts as absent, even if it is in the scan.

Table of evidence

| Result                                                       | Source                                                 | What was scored                             | Cases and validation                                                                                                                                                         |
|:-------------------------------------------------------------|:-------------------------------------------------------|:--------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| F1 and AUROC with another patient’s scan                     | Wang and colleagues, others’ models                    | answers for 18 findings                     | CT-RATE, one exchange, no intervals                                                                                                                                          |
| Region tokens, CRG 0.361 to 0.370 and GREEN 0.393 to 0.394   | MedRegion-CT’s authors, own model                      | reports                                     | 1,551 scans, internal, 30% of the training data, 95% intervals. 500 scans of another hospital                                                                                |
| Region tokens, F1 0.195 to 0.239                             | Reg2RG’s authors, own model                            | reports                                     | 1,564 scans derived from CT-RATE. Labels from RadBERT [Chen et al. 2024g, IV-A Datasets and Evaluation Metrics], averaging of the F1 not stated                              |
| Region tokens, 63.7 to 66.2 with the module for the position | OmniCT’s authors, own model                            | mean over questions and reports on 3D scans | M3D, CT-RATE, and 3D-RAD [Lin et al. 2026a, Section 4.1 Main Experiments]                                                                                                    |
| Restriction to a region                                      | Wang and colleagues, five others’ models and their own | reports, macro F1                           | CT-RATE, and abdominal scans of the Merlin data set. Labels from RadBERT for CT-RATE [Wang et al. 2026h, Section 2.1 Evaluation Protocol, ‘Aligned evaluation’]              |
| Nodules by size                                              | MedRegion-CT’s authors, own model and five others      | mention of a nodule                         | patients with nodules in the internal data [Kyung et al. 2025b, Section 5 Performance Analysis by Lesion Size], reference from two programs, limits of the classes not given |
| Outlines without effusion                                    | Li and colleagues, others’ data set                    | outlines                                    | RadGenome-ChestCT, 1,564 validation scans                                                                                                                                    |
| Lower F1 in flagged scans                                    | MedScribe’s authors, own system                        | reports                                     | 259 scans of CT-RATE, outlines not checked, labels from RadBERT [Orlando et al. 2026, S2 Baseline slice-count ablation and evaluation protocol]                              |
| Erased organ, 11% to 67% for public models                   | ORGANIC-3D’s authors, others’ models                   | answers                                     | CT-RATE, 3,002 scans, and the Merlin data, 5,109 abdominal studies [Liu et al. 2026b, Section 4.1 Datasets], no intervals                                                    |
| Erased organ, 31% to 97%                                     | the same, own model                                    | answers                                     | the same scans, no repeated runs reported, same kind of edit in training and test                                                                                            |
| Erased lesion, 51% to 70% for public encoders                | the same                                               | match of scan and sentence                  | 464 chest scans with outlines by radiologists. Tumours of the abdomen (§5): 926 scans of AbdomenAtlas 3.0 [Liu et al. 2026b, Section 4.1 Datasets]                           |
| Places of the evidence                                       | FORA’s authors, own model                              | strongest point inside the outline          | 33 scans with clots, 489 with kidney masses, 414 chest scans                                                                                                                 |
| Pairs of reports                                             | FORA’s authors, own model                              | omitted findings                            | 500 scans, internal validation                                                                                                                                               |

**To remember.** That an effect needs a control is secure. The subtraction itself is only an approximation for the share of withdrawn statements. The published values come mostly from one study and wait for a repetition by an independent group.

## Further reading

- Liu et al. (2026): ORGANIC-3D, the tests with erased organs and lesions, matched pairs, and the loss for dependence (Liu et al. 2026b).
- Wang et al. (2026): when it helps to restrict a language model to the tokens of a region, with a run on exchanged scans (Wang et al. 2026h).
- Kyung et al. (2025): MedRegion-CT, region tokens, detection by size, and distorted outlines (Kyung et al. 2025b).
- Er et al. (2026): FORA, places of the evidence with their chance levels, and a clear statement of what they do not show (Er et al. 2026).
- Jacovi and Goldberg (2020): what it means that an explanation is faithful, and why a plausible one is not enough (Jacovi and Goldberg 2020).
- Zeiler and Fergus (2013): the first occlusion maps in this collection, and still a clear description of the method (Zeiler and Fergus 2013).

## References

- Bumgardner et al. 2026. Curriculum-Driven 3D CT Report Generation via Language-Free Visual Grafting and Zone-Constrained Compression. https://arxiv.org/abs/2603.23308
- Chen et al. 2024g. Large Language Model with Region-guided Referring and Grounding for CT Report Generation. https://arxiv.org/abs/2411.15539
- Er et al. 2026. Reliable and grounded reporting of any computed tomography scan with FORA. https://arxiv.org/abs/2611.32823
- Hamamci et al. 2024b. Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography. https://arxiv.org/abs/2403.17834
- Jacovi and Goldberg 2020. Towards Faithfully Interpretable NLP Systems: How should we define and evaluate faithfulness?. https://arxiv.org/abs/2004.03685
- Kyung et al. 2025b. Region-Aware Multimodal Large Language Model via SlowFast Tokenization and Pseudo-Mask Guidance for 3D CT Report Generation. https://arxiv.org/abs/2506.23102
- Li et al. 2026b. Positive, Negative, or Unmentioned: Constrained 3D CT Report Generation via Masked Diffusion. https://arxiv.org/abs/2611.38834
- Lin et al. 2026a. OmniCT: Towards a Unified Slice-Volume LVLM for Comprehensive CT Analysis. https://arxiv.org/abs/2602.16110
- Liu et al. 2026b. ORGANIC3D: Grounding 3D CT Vision Language Models in Organ Level Image Text Coupling. https://arxiv.org/abs/2611.23529
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Orlando et al. 2026. MedScribe: Clinically Grounded CT Reporting through Agentic Workflows. https://arxiv.org/abs/2605.01779
- Suprijadi et al. 2026. Resolution Meets Reduction: Efficient Visual Context for 3D Radiology Report Generation. https://arxiv.org/abs/2608.08713
- Wang et al. 2026a. Enhancing Fine-Grained Spatial Grounding in 3D CT Report Generation via Discriminative Guidance. https://arxiv.org/abs/2604.10437
- Wang et al. 2026f. 3DMedAgent: Unified Perception-to-Understanding for 3D Medical Analysis. https://arxiv.org/abs/2602.18064
- Wang et al. 2026h. Decompose and Describe: Narrowing the Diagnosis-to-Report Gap in 3D CT Report Generation. https://arxiv.org/abs/2611.30458
- Wasserthal et al. 2022. TotalSegmentator: robust segmentation of 104 anatomical structures in CT images. https://arxiv.org/abs/2208.05868
- Zeiler and Fergus 2013. Visualizing and Understanding Convolutional Networks. https://arxiv.org/abs/1311.2901
