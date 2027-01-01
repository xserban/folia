# Clinical questions and levels of evidence

Source: https://xserban.github.io/folia/pinn-cardio/posts/hc1-clinical-questions/ · Version 0.12 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Zhu et al. 2026a, Section 2.1 Fractional Flow Reserve (FFR)], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how to judge a number that a program computes from a patient’s scan. It follows one made-up patient with a narrowed coronary artery, separates what was measured from what was assumed, and defines the levels of evidence for the whole series. The lecture opens the series on cardiovascular medicine and engineering. It assumes no medical knowledge, and only a general idea of what a neural network is. Nothing in it is medical advice.*

## Introduction

The coronary arteries supply the heart muscle with blood. If one of them is narrowed, the muscle behind the narrowing may receive too little blood during exercise, which can cause chest pain. Whether a narrowing has this effect cannot be read from its appearance alone, because the flow also depends on the length of the narrowing, on the size of the muscle behind it, and on the small vessels in that muscle.

Doctors therefore use a pressure measurement. During a catheter examination, a thin wire with a pressure sensor is passed through the narrowing while a drug widens the small vessels, so that the flow is as large as it can become. The pressure behind the narrowing is divided by the pressure in the aorta. This pressure ratio approximates [Zhu et al. 2026a, Section 2.1 Fractional Flow Reserve (FFR)] the fractional flow reserve (FFR), the share of the normal maximal flow that still passes. A ratio of 0.80 or less [Zhu et al. 2026a, Section 2.1 Fractional Flow Reserve (FFR)] is generally regarded as significant for the flow. A document of the US Food and Drug Administration (FDA) of 2014, which is described in §4, uses the same limit [FDA De Novo DEN130045 (FFRCT v1.4), HeartFlowNXT]. A clinical review of 2026 reports that, for patients with stable coronary disease, the European guidelines of 2024 give the measurement their strongest recommendation [Sparasci et al. 2026, 3.1.1. Pre-PCI Functional Assessment: Clinical Value] for narrowings of intermediate severity, together with similar pressure indices that need no drug.

The measurement requires a catheter in the coronary arteries. It would be useful to obtain the ratio from an image that is taken from outside, and several methods now compute it from a CT scan. Some of them solve the equations of the flow, and others use a neural network. This lecture asks how one can judge such a computed number, and uses the coronary arteries as its example throughout.

**Running example.** A patient has had chest pain on exertion for some months. A CT scan of the coronary arteries shows a narrowing of 50% of the diameter in one artery, which is an intermediate severity [Sparasci et al. 2026, 3.1. Functional Assessment of Epicardial CAD]. A program computes from the same scan a pressure ratio of 0.78 behind the narrowing. The decision is whether the patient should be referred for a catheter examination. **The patient is made up.** The 50% and the 0.78 are values chosen by us, and nothing in this lecture is advice for the treatment of a real patient.

Five lines are enough to describe what the number 0.78 rests on:

| Line              | For this patient                                                                                              |
|:------------------|:--------------------------------------------------------------------------------------------------------------|
| **Decision**      | Refer for a catheter examination, or not                                                                      |
| **Measured**      | The shape of the coronary arteries, on the CT scan                                                            |
| **Assumed**       | The maximal flow through the artery, and the resistance of the small vessels behind the narrowing             |
| **Computed**      | The pressure ratio behind the narrowing, 0.78, by a flow simulation or by a network that has learned from one |
| **Compared with** | The pressure wire, in other patients who were examined with both methods                                      |

The number itself is only one of the five lines. Two of the others are easily overlooked: what was assumed for this patient, and what the method was compared with in earlier ones. The same five lines are used in all lectures of this series, for the heart muscle, the aorta, the brain, and the lung.

**The series.** Its question is what a learned model adds to a decision about a patient’s heart and vessels, compared with what one would know without it. This lecture provides the means to judge that. Lectures 2 to 9 each treat one part of the heart and the vessels or one kind of measurement, and Lecture 10 collects the evidence and describes how a model reaches clinical use. The networks themselves are taught in the series on physics-informed networks, beginning with pn1, and the classical models in the series on computational cardiovascular modelling, beginning with cm1.

**Outline.** §1 presents three ways to compute the pressure ratio and what each has been compared with. §2 separates three tasks that a learned model can have. §3 returns to the lines “measured” and “assumed” and asks which assumption decides about the result. §4 defines six levels of evidence. Lectures 2 to 9 refer to them in plain words, and Lecture 10 uses their numbers. §5 contains the main calculation, which translates a published agreement into the difference to expect in one patient. §6 asks how much time a faster step saves, and §7 what a wrong answer costs and which patients the studies leave out.

**To remember.** Before you judge a method, fill in the five lines: decision, measured, assumed, computed, compared with. A line that cannot be filled in from the paper shows where to be careful.

## 1. One narrowing, three ways to compute it

**In short.** The pressure ratio can be computed from a CT scan by a full flow simulation, by a simplified one, or by a network that has learned from a simulation. On the same 125 narrowings, one network agreed almost perfectly with its simulation and much less well with the pressure wire. Both numbers are correct, and they answer different questions.

All three ways begin with the same step. The inner channel of the arteries is traced on the CT scan, by a program and usually with corrections by hand. The result is a three-dimensional shape without any flow in it. What follows differs.

### Two solvers and a network

**The full simulation** divides the channel into many small cells and solves the equations of the flow in each of them. This is computational fluid dynamics (CFD). It describes the flow in all three dimensions, and in early systems the computation could last hours [Javid and Hosseini 2024, HOW TO PERFORM FFRCT?].

**The simplified simulation** follows only the mean flow and the pressure along the centre line of each vessel, and it uses formulas for the loss of pressure in a narrowing. It is a reduced-dimensional model, and it is less time-consuming [Javid and Hosseini 2024, HOW TO PERFORM FFRCT?].

**The network** solves no equation when it is used. An example was published in 2016 by nine authors, who all gave an address at the company Siemens. They let a solver compute the ratio in a large number of artificial coronary arteries and trained a network on the results [Itu et al. 2016 (abstract), ¶4]. Such a network is called a surrogate, a fast copy of a solver. It has seen pairs of shapes and computed ratios, and no measured pressure.

**To remember.** Find out what the training values of a network were. If they were computed, the network has learned to imitate a solver, together with the assumptions of that solver.

### Two comparisons of the same network

The authors tested the network on 87 patients with 125 narrowings, in two ways. Only the abstract of their paper was available to us.

The first comparison was with the solver from which the network had learned. The correlation, a number that is 1 when all points lie on one rising line, was 0.9994 [Itu et al. 2016 (abstract), ¶4]. A correlation does not show whether the values themselves are equal, so it has to be read together with the differences. Their mean was −0.0008, with a spread of about 0.004 [Itu et al. 2016 (abstract), ¶4]. The network is therefore an almost exact copy.

The second comparison was with the pressure wire in the same narrowings. In this lecture, a narrowing is called *significant* if the wire shows a ratio of 0.80 or less. Here the correlation was 0.73 [Itu et al. 2016 (abstract), ¶4]. The network recognised 82% of the significant narrowings [Itu et al. 2016 (abstract), ¶4] and classified 84% of the others correctly. In numbers of narrowings, it missed 7 of the 38 significant ones, and it raised a false alarm for 14 of the other 87 .

> **Calculation.** From the rates to the narrowings: Missed: 38 × (1 − 0.816) = 7; False alarms: 87 × (1 − 0.839) = 14; Together: 21 of 125

The two results do not contradict each other. The first describes how well the network copies, and the second how well solver and network together describe the patient. The difference between 0.9994 and 0.73 cannot come from the copying, because the copy is nearly exact. It comes from what the network shares with its solver, namely the traced shape, the assumed flow, and the simplifications of the equations, and from the uncertainty of the wire itself. More training on the same solver removes none of this.

What does the network add, then? In a later registry, a collection of examined cases, with 351 patients from five centres, network and solver distinguished significant from other narrowings equally well, with the same area under the curve of 0.84 [Coenen et al. 2018 (abstract), ¶4], and both were better than the visual assessment of the CT scan, which reached 0.69. In this measure, 1 is a perfect separation and 0.5 is no better than chance (see M8 §4). The gain of the network over its solver is thus the time (see §6), and the gain over the image alone belongs to the computed ratio, whichever way it is computed. For the women of the registry, a much smaller group than the men, the gain of the learned ratio over the image was not statistically significant [Baumann et al. 2019, Publication]. In so small a group, this does not show that women gain less than men. Lecture 4 treats the accuracy of such ratios in detail.

For the made-up patient, the solver and its copy would give nearly the same 0.78. If the program shows 0.78 a second time by another method that uses the same shape and the same assumed flow, this does not confirm the first result.

**To remember.** Ask of every learned result what the solver behind it gives with the same inputs, and what both give against a measurement. Agreement between a copy and its original says little about the patient.

## 2. What a learned model can do

**In short.** A learned model can replace a solver, estimate a quantity that nobody measured, or build an image from incomplete data. Each task has its own typical error and needs its own comparison.

The network of §1 has one particular task. In the other lectures of this series, networks with quite different tasks appear under similar names, such as “physics-informed” or “AI-based”. Three tasks can be distinguished by what is known at the start and what is wanted.

**Replacing a solver.** The inputs are known or assumed, and the result could be computed by a classical program. The network gives nearly the same result in less time. This is a forward problem. Besides networks for a fixed set of inputs there are neural operators, which accept whole fields or curves as input (see pn2 in the series on physics-informed networks). The typical error occurs in cases that differ from the training examples.

**Estimating a hidden quantity.** Something was measured, but not the quantity of interest. The model has to work backwards from the measured effect to its cause, for example from the observed velocity of the blood to the resistance of the small vessels. This is an inverse problem, and physics-informed neural networks are often used for it (see pn1 §1). Its typical error is that several answers fit the measurement equally well. For coronary arteries, a review of 2026 calls this a central difficulty, because several combinations of outlet resistances and degree of widening [Zhu et al. 2026a, Section 3.3.1 Classic PINNs and challenges] can lead to plausible pressures.

**Reconstructing an image.** The scanner records less data than a complete image needs, usually to shorten the examination. The network supplies the missing part from what it has learned about images. The physics is here the known relation between an image and the recorded signal, not the mechanics of the heart. The typical error is a plausible structure that the data do not support, or a real one that is lost (see Lecture 8).

| Task                       | Known at the start               | Wanted                                           | Comparison that tests it                                                |
|:---------------------------|:---------------------------------|:-------------------------------------------------|:------------------------------------------------------------------------|
| Replace a solver           | All inputs, some of them assumed | The solver’s result, faster                      | First with the solver, then with a measurement in patients              |
| Estimate a hidden quantity | Some measured effects            | The cause, or a value where nothing was measured | A direct measurement of that quantity, which was not given to the model |
| Reconstruct an image       | A part of the recorded signal    | The complete image                               | A complete recording, and best a separate one                           |

One product can combine several tasks. A program for the pressure ratio may use one network to trace the arteries and another to replace the solver. In that case each step needs its own test, and the whole needs one more.

**To remember.** Determine first which of the three tasks a model has, because this tells you which comparison to look for. A test that suits one task, such as agreement with a solver, can leave the main error of another untested.

The questions of the other lectures

Each of the following lectures begins with one decision and the five lines of the introduction. The table names the question of each lecture and the task in which learned models mostly appear there.

| Lecture | Question                                                                                                           | Main task         |
|:--------|:-------------------------------------------------------------------------------------------------------------------|:------------------|
| 2       | Where does an abnormal electrical wave circulate in the heart, and what can a few measured points show of it?      | Estimate, replace |
| 3       | How stiff is the heart muscle, and how well does the heart pump?                                                   | Estimate, replace |
| 4       | Does a coronary narrowing limit the flow?                                                                          | Replace           |
| 5       | How high is the pressure in the aorta, and how dangerous is a narrowed or widened one?                             | Estimate, replace |
| 6       | Which bulge of a brain artery may rupture, and which arteries have narrowed after a bleed?                         | Replace, estimate |
| 7       | How high is the pressure in the lung without a catheter, and how does blood flow after heart surgery in childhood? | Estimate, replace |
| 8       | What was recorded in an image, and what was added?                                                                 | Reconstruct       |
| 9       | Can a wearable sensor follow the blood pressure, and what can a digital twin of one person predict?                | Estimate          |
| 10      | How does a model reach clinical use, and how far has each application come?                                        | All three         |

**To remember.** Compare the rows by their tasks and not by the organs. Methods and typical kinds of error often carry over from one organ to another when the task is the same. The size of the error does not, and has to be measured again.

## 3. Measured, assumed, computed

**In short.** A computed value combines what was measured in the patient with what was assumed. Often one assumption sets the scale of the answer. For the coronary pressure ratio it is the maximal flow through the artery. In the made-up patient, a flow 20% below the assumed one moves the ratio from 0.78 to a value above 0.80.

A result that is computed from a patient’s own scan looks as if it were measured in that patient. Usually only a part of it is. The five lines of the introduction separate this part from the rest, and the line “assumed” deserves the most attention, because an assumption is not visible in the computed number.

### The line between image and flow

The CT scan shows where the blood can flow. It does not show how much blood flows. A solver needs both, so the missing part has to come from elsewhere. The flow into the arteries is often estimated from the size of the vessels and the mass of the heart muscle [Zhu et al. 2026a, Section 2.2.1 3D Navier-Stokes Equations], with rules that were found in groups of people. The small vessels in the muscle are too fine for the scan. They are represented by a resistance at the end of each artery, and this setting is often the most influential and the most uncertain part of the model [Zhu et al. 2026a, Section 2.2.1 3D Navier-Stokes Equations]. The effect of the drug that widens these vessels is assumed as well. None of these quantities is commonly observed [Zhu et al. 2026a, Section 3.1.1 Full-order CFD] when a scan is taken in practice. How a solver uses them is described in cm10 §2, in the series on computational cardiovascular modelling.

A network that copies the solver contains the same assumptions, although it no longer shows them. The network of 2016, in the version used in a later study, receives 28 features of the coronary tree [Eberhard et al. 2020, FFR\<sub\>CT\</sub\>]. The assumed flow is not among the inputs that a user could change. It was fixed when the training examples were computed.

**To remember.** List what the image shows and what it cannot show before you read the results. Whatever the solver needs and the image does not show was either measured in another way or assumed, also in a network that never mentions it.

### The assumption that sets the scale

Not every assumption matters equally. For some, a moderate change hardly alters the result. Others multiply it, and these set the scale. The image alone cannot reveal whether such an assumption is wrong, because the wrong and the right value are equally compatible with the image.

In the made-up patient, the solver was given a certain maximal flow and found a ratio of 0.78. The narrowing thus takes away 22% of the pressure in the aorta. How much would it take away if the true flow through the narrowing were 20% smaller, for example because the small vessels of the muscle are diseased and cannot widen fully?

The loss of pressure in a narrowing has two parts. The friction at the wall grows in proportion to the flow. The part that is lost in the eddies behind the narrowing grows with the square of the flow. The true mixture depends on the shape, but it lies between the two extremes. If all of the loss were in proportion to the flow, the ratio would become 0.82. If all of it grew with the square, the ratio would become 0.86 . In both cases the result has moved from below 0.80 to above 0.80, although the image and the narrowing are the same.

> **Calculation.** The ratio at another assumed flow: Loss of pressure at the first flow: 1 − 0.78 = 0.22 of the pressure in the aorta; All of the loss in proportion to the flow: 0.22 × 0.8 = 0.176, ratio 0.82; All of the loss with the square of the flow: 0.22 × 0.8² = 0.141, ratio 0.86

Figure 1 shows this dependence for other flows. The ratio of this patient already reaches 0.80 when the flow is between 5% and 9% smaller than assumed. The error can also have the other direction: a true flow larger than assumed can move a ratio from above 0.80 to below it. A result of 0.60 would stay below the limit at a flow 20% smaller, between 0.68 and 0.74 , because it is far from it. The importance of an assumption thus depends on the distance between the result and the limit of the decision. Lecture 4 carries out a similar calculation for the resistance of the small vessels.

> **Calculation.** A ratio of 0.60 at a flow 20% smaller: All of the loss in proportion to the flow: 1 − 0.40 × 0.8 = 0.68; All of the loss with the square of the flow: 1 − 0.40 × 0.8² = 0.74

Close to the limit, the measured shape matters as well. At a given flow, the loss of pressure falls roughly with the fourth power of the diameter. A channel that is 5% wider than traced, a value chosen by us, would therefore also give a ratio of about 0.82 . Which of the two errors matters more depends on how large each can be in practice.

> **Calculation.** The ratio with a wider channel: Loss with a channel 5% wider: 0.22 ÷ 1.05⁴ = 0.18; Ratio: 1 − 0.18 = 0.82

**Figure 1.** The image fixes the shape, and the assumed flow decides on which side of 0.80 the ratio lies. The upper part shows what was measured, assumed, computed, and used for comparison. The lower part shows the ratio of the made-up patient for other values of the assumed flow, with a band between the two extreme laws for the loss of pressure. *Try:* move the assumed flow and find the point at which the whole band lies above 0.80. *Simplified:* one narrowing, the pressure in the aorta unchanged, and no other losses along the artery.

This does not mean that the computed ratio is useless. The rules for the flow are meant to be right on average for the groups from which they were taken, and the comparison with the wire in §1 includes their errors. It means that a precise shape does not make the result precise, and that a patient who differs from the group, here in the small vessels, can receive a wrong value without any warning in the image.

**To remember.** Look for an assumption that sets the scale of the result. Change it, and also the measured inputs, each by an amount that is plausible for the patients concerned, and see which change moves the result most. The effort belongs to that input, because a finer solver or a larger network does not correct it.

## 4. Levels of evidence

**In short.** Six levels describe what a computed result was compared with, from a simulation up to a prospective study in patients and an official clearance. The kind of comparison decides the level, not the number of patients. The same network can therefore stand on level 1 with one result and on level 4 with another.

The five lines of the introduction end with “compared with”. For the network of §1 this line had two entries, the solver and the wire, and they differed greatly in what they showed. If every lecture described such differences anew, results from the heart, the brain, and the lung could hardly be compared. This section therefore defines a common scale. The later lectures say in plain words with what a result was compared, and Lecture 10 sets the results side by side with the numbers of this scale.

The scale is made for a computed quantity that can be set beside a reference, such as a pressure. A predicted event, for example a heart attack within five years, is judged by what later happened to the patients.

### The six levels

The levels are our own ordering, made for this series. They belong to a result and not to a method, so that one paper can contain several. They say what a result was compared with, and on level 5 also that the study was planned in advance. They do not say how good the study was otherwise.

| Level                               | The result was compared with                                                                                                                                                                   | Example                                                                                                                              |
|:------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------|
| **1. Simulation**                   | Another computation. This holds also if the shapes come from patients                                                                                                                          | The network of 2016 against its solver, in 125 narrowings                                                                            |
| **2. Bench, tissue, or animal**     | A measurement outside of living people                                                                                                                                                         | A solver for the coronary flow against velocities measured in a laboratory model                                                     |
| **3. People, technical reference**  | A measurement in people that is not the clinical one for this quantity, or that comes from the same scan. Also: a value to which the model was fitted, and a first test in one or a few people | Pumping function of the heart from an artificially shortened MRI recording, against the complete recording of the same scan (see §5) |
| **4. Patients, clinical reference** | The measurement that doctors use for this quantity, in a group of patients                                                                                                                     | The same network of 2016 against the pressure wire, in the same 125 narrowings                                                       |
| **5. Prospective study**            | As on level 4, but the study was planned before the data were collected, with a fixed model                                                                                                    | A full flow simulation against the wire, in 254 patients                                                                             |
| **6. Official clearance**           | No stronger comparison, but a decision of an authority about a stated use                                                                                                                      | The same simulation program, admitted in the United States in 2014                                                                   |

The examples for levels 2, 5, and 6 come from one document, the published decision of the US Food and Drug Administration (FDA) on a program for the pressure ratio from CT. The program solves the flow equations and contains no learned copy of a solver, as far as the document describes it. Its method was compared with flow measurements in a laboratory model [FDA De Novo DEN130045 (FFRCT v1.4), PERFORMANCE TESTING - BENCH], its accuracy was tested in a prospective study at several hospitals [FDA De Novo DEN130045 (FFRCT v1.4), HeartFlowNXT] with 254 patients [FDA De Novo DEN130045 (FFRCT v1.4), HeartFlowNXT], and the FDA granted the request [FDA De Novo DEN130045 (FFRCT v1.4), CONCLUSION] on 26 November 2014 [FDA De Novo database entry DEN130045, Device Classification Under Section 513(f)(2)(De Novo)].

Level 6 stands apart. A clearance is a status, and it rests on evidence of one of the other levels. It also holds only for the stated use, for example for patients with stable complaints, and only for the version that was examined. Lecture 10 §2 describes the procedure.

Figure 2 shows the examples in their order. The network of 2016 appears twice, with the same patients in both places.

**Figure 2.** The comparison decides the level. The same network, tested on the same 125 narrowings, stands on level 1 with its agreement with the solver and on level 4 with its agreement with the wire. *Try:* choose one of the other examples and see which levels it occupies. *Simplified:* one example for each level, and no statement about how good the results were. A level says what a result was compared with, not that the study was good or that the test was passed well.

**To remember.** Assign the level to the single result, by asking what stood on the other side of the comparison. Then read the result itself and the number of patients. The level says which question was tested, and not how much was learned: an excellent result on level 1 does not show agreement with patients, and a result on level 4 in a small group of patients can leave the answer open.

### Four rules for difficult cases

**The number of patients does not raise the level.** A test on the scans of 5,000 patients against a solver remains on level 1, because the solver supplies the reference. The number matters within a level, where it makes a result more precise. There is one exception: a test in one or a few people stays on level 3, even if the reference is the clinical one, because it shows that a method can be used and hardly how accurate it is. There is no sharp limit between a few people and a group, so the number should always be given beside the level.

**Agreement between two computations is not agreement with the patient.** This holds for a copy and its solver, where the comparison is called verification of the surrogate. It also holds for two independent programs. In a study of 72 patients from one hospital, two commercial programs were applied to the same scans. One found a ratio in the significant range in 35 of 216 vessels, the other in 47 [Li et al. 2024, Bland-Altman consistency analysis]. No pressure wire was used, so the study shows that the programs differ and not which of them is closer to the truth. It belongs to level 1, although the scans come from patients, because both values were computed.

**A fit is not a test.** If a model was adjusted until it reproduced a patient’s data, its agreement with these data shows that it can be adjusted. The adjustment is called calibration. It does not count as independent validation [Lwele and Chikweto 2026, Section 8 Verification, Validation, and Uncertainty Quantification], so that such a result reaches level 3 at most. A test needs data that the model has not seen.

**Training and test need different patients.** Two vessels of one patient, or two scans, resemble each other. If one of them is used for training and the other for testing, the test is easier than reality. A result in patients therefore counts fully only if the paper states that no patient belonged to both groups. If a network was trained on patients of the same group and the paper does not say how they were divided, or whether all patients of the result belong to the test group, the level stays the same, and the note “split not stated” is added, as in §5 and in Lecture 10. The network of 2016 learned from artificial arteries, so this question does not arise for it.

Four further rules

These rules settle cases that occur in the later lectures.

- **When an image is a clinical reference.** An imaging measurement counts as a clinical reference if doctors use it for this quantity in this situation, and if it does not come from the same recording and the same automatic processing as the result under test. Otherwise it is a technical reference, and the result reaches level 3 at most.
- **A copy and its solver.** A copy can be expected to come no closer to the wire than its solver in the mean squared difference, if its copying error is zero on average and not correlated with the error of the solver. The correlation with the wire, and the share of narrowings on the right side of 0.80, are not limited in this way. They can rise or fall a little by chance (see Lecture 10 §1).
- **No comparison, no level.** A computed value that was compared with nothing, or only with values published for other patients, has no level.
- **Dates.** A clearance is given with its date and the document that states it, because the version and the permitted use can change.

**To remember.** For a doubtful case, ask whether the reference could have shown the error in question. A reference that shares the recording, the processing, or the assumptions of the method shares their errors as well.

**To remember.** Four questions settle most cases: what was the reference, was it measured or computed, had the model seen these data, and had it seen these patients?

### Trials of a strategy

A further kind of study does not appear among the levels. In a randomised trial, patients are assigned by chance to one of two ways of proceeding, for example with and without a computed ratio, and one records what happens to them. In this way one tests the consequences of using the number and not the number itself.

The TARGET trial in six Chinese hospitals is an example with a learned ratio. Its program was not the network of 2016 but a product of another company [Yang et al. 2020 (TARGET design), Measurement]. The trial included 1,216 patients with stable disease and narrowings of 30% to 90% on the CT scan [Yang et al. 2023 (TARGET, abstract), ¶4]. Half of them were treated according to a procedure that used the learned ratio, and the other half received the usual care. With the ratio, fewer of the examinations with a catheter had no consequence, 28% against 46% [Yang et al. 2023 (TARGET, abstract), ¶4]. In numbers of patients, these are 119 against 223 in two groups of equal size. Of the 104 fewer patients, by our count 42, or about 40%, arise only because more patients were treated, since an examination that is followed by a treatment does not count. Serious events within a year did not differ clearly [Yang et al. 2023 (TARGET, abstract), ¶4]. Lecture 4 §4 presents the trial with this calculation, the choice of the main question, and two further trials.

Such a trial can succeed although the number is inaccurate in many patients, for example if the usual care refers many patients without need. It can also fail although the number is accurate, if doctors do not act on it. Accuracy and benefit are therefore two questions, and a decision about introducing a method needs both.

**To remember.** For a trial, note what the two groups did and which event was counted. A favourable result supports the whole procedure in comparison with that usual care. It does not tell how close the computed number was to the measured one.

## 5. Agreement in single patients

**In short.** A published correlation says little about one patient, because it also depends on how different the patients of the group are. The limits of agreement say more. For an artificially shortened MRI recording with a correlation of 0.98, they correspond to a standard deviation of 3.6 percentage points among 355 people. If the differences are roughly normal, the values from the shortened and the complete recording differ by more than about 7 points in about 1 person in 20.

Once the level is clear, the result itself has to be read. Most papers summarise the agreement of two methods in one or two numbers for the whole group. A decision, however, concerns one patient at a time. This section shows how the published numbers can be translated into the difference that has to be expected in a single patient.

The example comes from cardiac MRI, because the paper states all the values that the calculation needs. The quantity is the ejection fraction, the share of the blood in the left ventricle that is ejected with each beat, in per cent. Doctors use limits for it as for the pressure ratio. In patients with a severely narrowed aortic valve and no symptoms, for example, an American guideline of 2020 and a European one of 2025 recommend replacing the valve if the ejection fraction is below 50% [Desai et al. 2026, 2. Current Guideline Recommendations], as a review of 2026 reports.

### From the limits of agreement to one patient

The network in the example reconstructs MRI images of the beating heart from a small part of the usual data, at an acceleration factor of eight (see Lecture 8 §2 for what this number counts). Nobody was scanned faster for this test. The recordings were complete, and the greater part of the data was removed afterwards by the computer [Wang et al. 2025c, Database preparation]. “Shortened” has this meaning here. From one of the public collections, only finished images were available, and the recording was calculated from them [Wang et al. 2025c, Database preparation]. Its authors measured the ejection fraction twice in 355 people, healthy ones and patients. One value came from the reconstructed images, and the other from the complete data of the same scan, with the same automatic analysis [Wang et al. 2025c, Clinical applicability of automated imaging phenotyping for diagnostic support]. It is a test by the authors on their own method, published as a preprint, and by the rules of §4 it belongs to level 3 (Wang et al. 2025c). It also carries the note “split not stated”. The paper set people aside for the test [Wang et al. 2025c, Database preparation], but it does not say whether all 355 are among them.

For each person there is thus one difference between the two values. Its mean over all persons was 0.58 percentage points [Wang et al. 2025c, Clinical applicability of automated imaging phenotyping for diagnostic support]. This is the *bias*, the part of the error that all have in common. It is small, but it says nothing about single persons, because positive and negative differences cancel in a mean.

The spread of the differences is described by the limits of agreement. They enclose about 95% of the single differences and were −6.5 and +7.6 points. For differences that follow a normal distribution, they lie 1.96 standard deviations below and above the mean. The width between them is therefore 3.92 standard deviations, and this gives

$$
\text{standard deviation} = \frac{7.62 + 6.46}{3.92} \approx 3.6 \text{ points.}
$$

The 3.6 points describe how much the difference between the shortened and the complete recording varies among the 355 people, each scanned once . They do not show how much it would vary if the same person were examined repeatedly. Half of the width is 7 points. Hence in about 1 person in 20 the two values are more than about 7 points apart, with the small bias included. A difference of more than 5 points occurs in about one person in six .

> **Calculation.** Standard deviation of the difference between the two values: Width between the limits: 7.62 + 6.46 = 14.08 points; The limits lie 1.96 standard deviations on each side: 14.08 ÷ 3.92 = 3.6 points; Half of the width: 7.0 points

> **Calculation.** Patients with a difference of more than 5 points: Normal differences with mean 0.58 and standard deviation 3.6; Above +5: 11%, below −5: 6%, together about 17%

What this means depends on the distance to the limit of the decision. A value of 65% from the shortened recording lies 15 points above the limit of 50%, and a difference of 7 points changes nothing. A value of 54% is different, because a difference of 5 points, which is not rare, can place the value of the complete recording below 50%. The same accuracy is sufficient for the first person and insufficient for the second.

This assumes that the differences are about equally large for weak and for healthy hearts. If they are larger for weak hearts, the limits of the whole group are too favourable for a person near 50%. A plot of the differences against the values can show this.

The calculation describes only what the shortening of the recording adds. If the same person were scanned again on another day, the value would vary too, and the paper does not report by how much. A scan that is really shorter could also differ from one that was thinned by the computer. The 3.6 points are therefore no measure of the total uncertainty of the method.

**To remember.** Divide the width between the limits of agreement by 3.92 to obtain the standard deviation of the differences among patients. For a single result, first correct for the bias (subtract it, if the differences were taken as new method minus reference), and then compare about twice the standard deviation with the distance between this result and the limit of the decision. This holds if the differences are roughly normal and equally large near the limit.

### What a correlation adds

The same study reports a correlation of 0.9767 for the same values. This sounds more impressive than 3.6 points, but it contains less information. A correlation compares the differences between the two methods with the differences between the patients. If the group contains very different patients, even clearly deviating values lie close to one line, and the correlation is high.

The published numbers allow an estimate of how large this effect is here. If the difference between the methods does not depend on the value itself, a correlation of 0.9767 and a standard deviation of 3.6 points require that the ejection fractions in the group vary with a standard deviation of about 16 points. Such a group contains both very weak and healthy hearts. In a more uniform group with a standard deviation of 8 points, the same network with the same differences would reach only 0.91 . Nothing about the method would have changed. A correlation also does not show a bias: if the network gave 10 points too much for every person, the correlation would be the same.

> **Calculation.** Spread of the group behind the correlation: For differences that do not depend on the value: r = s ÷ √(s² + 3.6²), with s for the standard deviation of the ejection fraction in the group; r = 0.9767 gives s = 16 points; s = 8 points gives r = 0.91

This is also why correlations from two studies cannot be ranked against each other, unless their groups are equally varied. For the network of §1, the correlation of 0.73 with the wire would likewise change if the same differences occurred in narrowings with more or less varied ratios. A comparison of two methods on the *same* patients does not have this problem. The MRI study contains one: for the same people and the same share of the data, a conventional reconstruction had limits of agreement of −9.9 and +42.2 points [Wang et al. 2025c, Clinical applicability of automated imaging phenotyping for diagnostic support], far wider than those of the network.

**To remember.** Read a correlation as a statement about a method in a particular group. To compare two studies, use the differences in the units of the quantity, together with the spread of each group.

## 6. The time saved for the user

**In short.** A network computed the pressure ratio 82 times faster than its solver. The whole analysis of a scan takes about half an hour, because a specialist first has to trace the arteries. By our estimate from two studies, it therefore becomes only about 1.12 times faster. This holds if both run in the same place. If the solver runs in an outside laboratory, the network can also save the transfer and the waiting. A fast step is most valuable where the same step is repeated many times without human work.

The most frequent argument for a learned copy of a solver is its speed. The factor in an abstract usually refers to the step that the network has replaced. For the doctor and the patient, the whole analysis counts, which means here all the work after the scan until the result is known.

### One fast step in a slow analysis

For the network of 2016, the authors measured 196 seconds for the solver and 2.4 seconds for the network [Itu et al. 2016 (abstract), ¶4] on the same workstation with eight processor cores. The flow step thus became 82 times faster . The two agreed closely (see §1), but the abstract does not give the accuracy of the solver against the wire. The solver was already of the simplified kind [Javid and Hosseini 2024, HOW TO PERFORM FFRCT?], which helps to explain why it needed only about three minutes.

> **Calculation.** Gain in the flow step: 196.3 s ÷ 2.4 s = 82

Before this step, the arteries have to be traced. In a later study with a program that contained this network, one reader needed 28 minutes on average for each patient [Eberhard et al. 2020, FFR\<sub\>CT\</sub\>] to build the coronary tree with the help of the program. If we assume that this work takes equally long whether a solver or a network follows, the analysis lasts 31.3 minutes with the solver and 28.0 minutes with the network. It becomes 1.12 times faster .

> **Calculation.** Gain in the analysis of one scan, from two studies: Before: 28 min + 196.3 s = 31.3 min; After: 28 min + 2.4 s = 28.0 min; 31.3 ÷ 28.0 = 1.12, or 10% less time

Even a flow step that takes no time at all would not help further. The 28 minutes remain, and they limit the gain to 1.12 . In general, a step that takes only a small share of the time can save no more than this share, however fast it becomes. This also holds for many patients, because the arteries of each one have to be traced. Figure 3 shows the two cases.

> **Calculation.** Upper limit of the gain: Flow step at no cost: 31.3 min ÷ 28 min = 1.12

**Figure 3.** Most of the time belongs to the work of the reader, so a faster flow step hardly shortens the analysis. The bars show the time for one patient with the solver and with the network. *Try:* reduce the work of the reader and see when the flow step begins to matter. *Simplified:* the times of the flow step and of the reader come from two different studies, the reader is assumed to need equally long in both cases, and waiting and transfer of data are left out.

The two times come from different studies, so the 1.12 is our estimate and not a measured value. A direct comparison exists, which we know only through a review. It reports 40.5 minutes with the network and 43.4 minutes with the solver [Bednarek et al. 2025, ‘Overview of AI solutions’], a factor of 1.07 . The review does not say which steps these times contain, how many patients were examined, or on which computers, and it gives no values for the accuracy in this study. The length of the times suggests that the work of the reader is included.

> **Calculation.** Gain in the second study: 43.4 min ÷ 40.5 min = 1.07

The network saves more if the two methods run in different places. A flow simulation can require so much computing power that the scan is sent to an outside laboratory [Bednarek et al. 2025, ‘Overview of AI solutions’], and the network then also saves the transfer and the waiting. The reviews that we hold credit the use inside the hospital to the learned model. In the test of 2016, however, the simplified solver ran on the same computer as the network. None of our sources says whether it was also used inside hospitals.

**To remember.** For every factor of speed, ask which step was timed, and set it beside the time of the whole analysis, including any waiting for an outside laboratory. If the remaining steps take most of the time, improving them saves more than an even faster network.

### Where a fast copy is valuable

The conclusion is different if one patient needs many computations. Suppose that the arteries were traced slightly differently 1,000 times, to see how strongly the ratio depends on the tracing. If the variants are produced automatically, the solver needs 55 hours and the network 40 minutes . These times apply if the computations follow one another on one computer. The first may then be too long for the decision about one patient, and the second may be acceptable. With many computers side by side, the solver could also do it.

> **Calculation.** Time for 1,000 variants of one case: Solver: 1,000 × 196.3 s = 55 hours; Learned model: 1,000 × 2.4 s = 40 minutes

One condition is easily overlooked. A copy can only vary what is among its inputs. The network of 2016 receives features of the shape, so it can show the effect of another tracing. The assumed flow of §3, which decides about the made-up patient, is not an input and cannot be varied with it. For that purpose one would need the solver, or a network that was trained with the flow as an additional input.

The cost of the training examples has to be included as well. How to compute the number of patients after which a copy has repaid them is shown in pn6 §5, and pn6 §7 contains a checklist for claims about speed.

**To remember.** Consider a learned copy where many computations follow without human work in between, and check beforehand that the quantity you want to vary is one of its inputs.

## 7. Wrong answers and missing patients

**In short.** A computed ratio can be wrong in two directions, and the two errors have different consequences. How many of each occur depends not only on the method but also on how frequent significant narrowings are among the patients. Studies can leave out patients for whom a result is hard to obtain, so their accuracy does not automatically hold for everyone.

The network of §1 classified 104 of 125 narrowings as the wire did. Two things remain to be known: what a wrong result means for the patients behind the other 21, and whether the patients of a study resemble those for whom the method will be used.

### Two kinds of error

If the computed ratio is 0.80 or less and the measured one is higher, the computed result is a *false alarm*. If it is the other way round, a significant narrowing was *missed*. In its decision of 2014 on the simulation program (see §4), the FDA describes what each can lead to. A false alarm can cause an unnecessary catheter examination or treatment [FDA De Novo DEN130045 (FFRCT v1.4), BENEFIT/RISK DETERMINATION], with the risks of the procedure, in the worst case a heart attack, a stroke, or death. A missed narrowing may remain without the proper treatment [FDA De Novo DEN130045 (FFRCT v1.4), BENEFIT/RISK DETERMINATION], which can also end in a heart attack or death. The document names these risks without numbers for their frequency.

Neither error can be called the less serious one in general. Which balance is acceptable is a medical judgement, and it has to be made before the study. A single number such as the accuracy hides it, because it counts both errors alike. The two usual measures keep them apart. The sensitivity is the share of the significant narrowings that is found, and the specificity the share of the others that is correctly cleared.

How often a patient meets each error also depends on the group. The following table applies one made-up method, with a sensitivity and a specificity of 80%, to two made-up groups of 100 patients with one narrowing each.

| Of 100 patients                    | 30 have a significant narrowing | 10 have a significant narrowing |
|:-----------------------------------|--------------------------------:|--------------------------------:|
| Found                              |                              24 |                               8 |
| Missed                             |                               6 |                               2 |
| False alarm                        |                              14 |                              18 |
| Correctly cleared                  |                              56 |                              72 |
| Share of the alarms that are right |                             63% |                             31% |

The method is the same in both columns. In the second group, however, more than two of three alarms are wrong, because there are more patients without a significant narrowing who can cause one . The last row is called the positive predictive value, and the background module M8 §3 explains it further. For the doctor with one result on the screen, it is closer to the question than the sensitivity. It is a mean over all alarms, however. Close to the limit, a small error is enough to cross it, so an alarm at 0.78 can be expected to be false more often than one at 0.60.

> **Calculation.** Share of right alarms in the two groups: 30 patients with a significant narrowing: 24 of 38 alarms are right, 63%; 10 patients: 8 of 26, 31%

The table assumes that sensitivity and specificity are the same in both groups. This is not certain. If the patients without a significant narrowing in the second group were clearly healthy and the specificity therefore 95%, 64% of the alarms would be right, as many as in the first group .

> **Calculation.** The second group with a specificity of 95%: False alarms: 90 × 0.05 = 4.5; Right alarms: 10 × 0.8 = 8, or 8 ÷ 12.5 = 64%

The registry of §1 shows the effect of a smaller share of significant narrowings in real patients. The sensitivity and the specificity of the learned ratio were about the same in men and in women [Baumann et al. 2019, Publication], 78% and 79% against 75% and 81%. Of the alarms, 75% were right in men and only 61% in women (Baumann et al. 2019). The published values imply that significant narrowings were less frequent among the measured vessels of the women, about 28% against 45%, and this alone can explain the difference between the shares of right alarms .

> **Calculation.** Share of significant narrowings behind the published values: Odds of a significant narrowing = odds of a right alarm × (1 − specificity) ÷ sensitivity; Men: 0.75 ÷ 0.25 × 0.21 ÷ 0.78 = 0.81, a share of 45%; Women: 0.61 ÷ 0.39 × 0.19 ÷ 0.75 = 0.40, a share of 28%

**To remember.** Convert sensitivity and specificity into numbers of patients, with the share of significant narrowings that you expect in your own group. Then judge the two errors separately, because their consequences differ.

### Patients without a result or a reference

An accuracy is usually computed only from patients who have both a computed and a measured value. Some studies may count a failed computation as an error, so it is worth looking up which way was chosen. Three groups are often missing from an accuracy, or hardly contribute to it, for different reasons.

**Patients who were not admitted, or only in small numbers.** Studies may exclude patients whose situation is more complicated, and some groups are rarely included without being excluded. The FORECAST trial compared two strategies in British chest pain clinics: usual care, and a CT scan for everyone with a ratio from a classical simulation for selected patients. Its main endpoint was the cost [Curzen et al. 2021 (FORECAST), Trial endpoints], and it was paid for by the maker of the program, which had no part in design, conduct, or analysis [Curzen et al. 2021 (FORECAST), Trial design and oversight]. The trial did not admit patients with an acute coronary syndrome or an earlier procedure on the coronary arteries, such as a stent or a bypass [Curzen et al. 2021 (FORECAST), Patient population]. Other groups were admitted but less well represented. In the prospective study behind the clearance of 2014, carried out in Canada, Europe, and Asia, 64% of the patients were men, 1.2% were Hispanic, and none were Black [FDA De Novo DEN130045 (FFRCT v1.4), HeartFlowNXT]. Because more calcium in the arteries could be expected in these groups, the results for different amounts of calcium were compared with those of an American study that included them, and the performance was maintained below a calcium score of 1,000 [FDA De Novo DEN130045 (FFRCT v1.4), HeartFlowNXT], a measure of the calcium seen on the CT scan. This argument is indirect and does not replace a test in these groups. In the registry with the learned ratio, about a quarter of the patients were women [Baumann et al. 2019, Publication], so the values for women are much less certain than those for men.

**Patients without a reference.** The pressure wire requires a catheter examination, which is carried out only in patients with a reason for it. A comparison with the wire thus describes patients who had already been selected. In the prospective study of the FDA document, all were already scheduled for a catheter examination, and the authority noted that it is not clear whether the results hold for a broader population [FDA De Novo DEN130045 (FFRCT v1.4), BENEFIT/RISK DETERMINATION]. The distortion that such a selection can cause is called verification bias.

**Patients without a computed value.** Movement of the heart or a poor image can make the computation impossible. In FORECAST, 39 of 259 patients who were sent for the computation [Curzen et al. 2021 (FORECAST), Initial tests] received no result for technical reasons, which is 15%. In a small study of the learned ratio in patients with acute chest pain, there was no result in 18 of 56, or 32% [Eberhard et al. 2020, Feasibility of FFR\<sub\>CT\</sub\>], and these patients had a faster heartbeat than the others. In the PRECISE trial, the computation succeeded in 323 of 337 patients [Douglas et al. 2023 (PRECISE), Trial Intervention: Initial Testing], which leaves 4% without a result. An accuracy that is stated only for the successful scans says nothing about these patients, although each of them needs a decision.

The made-up patient has only had a CT scan, and no catheter examination has been planned. The studies against the wire mostly describe patients who were one step further. Whether their accuracy holds here is not known, and the share of significant narrowings may be lower than among them, because the wire is used in patients who were selected for it. If it is lower, and if sensitivity and specificity stay the same, an alarm is false more often than the studies suggest.

**To remember.** Before you apply a published accuracy, write down who was not admitted or hardly represented, who had no reference, and for whom the method gave no result. If your patients belong to one of these groups, the accuracy is unknown or uncertain for them.

## 8. Summary

**In short.** A computed value rests on measurements and on assumptions, and its worth depends on what it was compared with. Agreement with a solver, agreement with a measurement, and benefit in a trial are three different results. To apply any of them to one patient, one needs the difference to expect in single patients, the consequences of both kinds of error, and a group of patients that resembles this one.

- **Five lines.** Decision, measured, assumed, computed, and compared with describe any application of this series. For the coronary pressure ratio, the shape is measured, the maximal flow is assumed, and the ratio is computed.
- **Two comparisons of one network.** On the same 125 narrowings, the network of 2016 had a correlation of 0.9994 with its solver and of 0.73 with the pressure wire. It missed 7 of 38 significant narrowings and raised 14 false alarms among the other 87.
- **Three tasks.** A learned model replaces a solver, estimates a hidden quantity, or reconstructs an image. The task determines which comparison is needed.
- **The assumption that sets the scale.** In the made-up patient, the ratio of 0.78 rises to between 0.82 and 0.86 if the true flow is 20% smaller than assumed. The image cannot show this. An assumption matters most when the result lies close to the limit of a decision.
- **Six levels.** Simulation, bench, people with a technical reference, patients with a clinical reference, prospective study, and official clearance. The level says what a result was compared with, and on level 5 also that the study was planned in advance. The number of patients does not raise it, except that a test in one or a few people stays on level 3. The clearance is a status, and a trial of a strategy tests consequences and not accuracy.
- **Single patients.** Limits of agreement of −6.5 and +7.6 points correspond to a standard deviation of 3.6 points for the differences between an artificially shortened and the complete MRI recording, among 355 people scanned once. If the differences are roughly normal, the two values are more than about 7 points apart in about 1 person in 20. The correlation of 0.98 for the same values depends on the spread of the group.
- **Time.** By our estimate from two studies, a flow step that is 82 times faster shortens the analysis of a scan by a factor of only about 1.12, because the reader’s work remains. If the solver runs in an outside laboratory and the network in the hospital, the network also saves the transfer and the waiting.
- **Errors and missing patients.** With a sensitivity and a specificity of 80% in both groups, 63% of the alarms are right if 30 of 100 patients have a significant narrowing, and 31% if 10 have one. Patients who were not admitted or had no reference do not appear in the accuracy, and those without a result usually do not either.

## 9. Open questions

- **How large is the total uncertainty of a computed ratio in one patient?** The comparison with the wire contains the errors of the shape, of the assumed flow, and of the solver, and also those of the wire. The reference has its own variability [Zhu et al. 2026a, Section 4.2 Study design and bias (selection bias, reference standards)], for example from the position of the sensor. We found no study among our sources that separates these parts in the same patients.
- **Can the assumed flow be replaced by a measurement?** If the flow or the resistance of the small vessels could be estimated for each patient without a catheter, the assumption of §3 would lose its weight. The estimate would then need its own comparison with a measurement, and Lecture 4 describes how far this has come.
- **How accurate are the ratios in patients who are not sent for a catheter examination?** They have no reference today. A study would have to carry out an invasive measurement without a medical reason, which is hard to justify, or follow the patients over a long time and count events instead of measuring a pressure.
- **How different must training patients and later patients be before a learned copy fails?** The network of 2016 learned from artificial arteries and copied its solver well in 87 patients. For arteries with earlier treatment, unusual branches, or heavy calcium deposits, this does not follow.

## 10. Check yourself

**Explain**

1.  One network has a correlation of 0.9994 in the first comparison and of 0.73 in the second, for the same 125 narrowings. Why is neither value wrong, and which of them would change if the solver were improved and the network trained again?
2.  A new CT scanner shows the arteries with twice the resolution. Why can the computed pressure ratio of a patient still be wrong by as much as before?

**Estimate**

3.  A paper compares a computed ratio with the wire, always as computed minus measured. The limits of agreement are −0.10 and +0.12. What is the standard deviation of the differences among the narrowings? A patient has a computed ratio of 0.84. In which range does the measured ratio lie in about 95% of such cases, and what follows for the limit of 0.80?
4.  In another hospital the arteries are traced almost automatically, and the reader needs only 12 minutes. The solver there is a full simulation of 45 minutes, and a network needs 3 seconds. By which factor does the network shorten the analysis? Why is the result so different from the 1.12 of §6?
5.  A method has a sensitivity of 90% and a specificity of 75%. It is applied to 200 patients with one narrowing each, and 20% of these narrowings are significant. How many are missed, how many false alarms occur, and which share of the alarms is right?

**Diagnose**

6.  An abstract says: “Our AI computes the coronary pressure ratio in 5,000 patients within seconds, with a correlation of 0.99.” The reference was a flow simulation on the same scans. Which level does this result have, and which line of the five is missing in the claim?
7.  A method reached a correlation of 0.95 with the wire in one hospital and 0.80 in a second one. The standard deviation of the difference was 0.056 in both. Has the method become worse?

**Decide**

8.  You advise a hospital that has to choose between two programs. For the first, there is a study on 3,000 scans with the solver as reference. For the second, there is a prospective study with the pressure wire in 150 patients, with a sensitivity of 80%. Which information do you ask for before you compare them?
9.  A group wants to spend its next year either on a network that is ten times faster than its present one, which needs 2 seconds, or on a measurement of the flow in each patient’s coronary arteries. The aim is a more reliable decision near 0.80. What do you recommend?

**Research**

10. A trial assigns 2,000 patients by chance to a procedure with a learned ratio or to the usual care. With the ratio, unnecessary catheter examinations are halved. The authors conclude that their ratio is accurate. Which study would support this conclusion, and why can the trial have succeeded with an inaccurate ratio?

Answers

1.  The first value describes the copying, and the second the difference between model and patient. After an improvement of the solver, a new copy could again reach nearly 1 in the first comparison, because the solver stands on both sides of it. The second value could change, and only this comparison would show whether the improvement helps. The gain may be small, because the errors of shape and flow and the uncertainty of the wire remain.
2.  The scan shows the shape. The maximal flow and the resistance of the small vessels are assumed and set the scale of the result. A sharper image makes the measured part more precise and leaves the assumed part unchanged. If the error came from the assumed flow, it remains. If it came from an inaccurate tracing, the new scanner can reduce it.
3.  The width is 0.22, and 0.22 ÷ 3.92 = 0.056. The mean difference is 0.01, so the measured ratio lies around 0.83, with a range of about 0.72 to 0.94. The range includes 0.80. The computed value alone does not settle on which side the measured ratio lies. This assumes that the differences are roughly normal and as large near 0.84 as elsewhere.
4.  Before: 12 + 45 = 57 minutes. After: 12.05 minutes. The factor is about 4.7. The flow step took most of the time here, whereas it took about a tenth of it in §6. The gain depends on the share of the step that is replaced.
5.  40 of the 200 narrowings are significant. Of these, 36 are found and 4 missed. Of the 160 others, 40 cause a false alarm. Of 76 alarms, 36 are right, or 47%.
6.  Level 1, because the reference is a computation, although the scans come from patients and are many. The line “compared with” is missing. The line “assumed” is not mentioned either.
7.  Not according to these numbers. The differences vary equally strongly in both hospitals. For differences that do not depend on the value, the two correlations correspond to groups with standard deviations of the ratio of about 0.17 and 0.07. The second group was more uniform. The two numbers do not show whether the method has a constant offset in the second hospital, so ask for the mean difference as well.
8.  For the first program, a comparison with the wire is missing, and the 3,000 scans do not replace it. Ask how large the differences from the solver are, in units of the ratio, and whether the solver itself was compared with the wire. If the copy is close, its accuracy will be similar to that of its solver. For the second, ask for the specificity, the intervals of both values, the number of scans without a result, the patients who were not admitted, and the share of significant narrowings. Ask for both whether the version on sale is the version that was tested.
9.  Rather the measurement of the flow. The network already takes a negligible share of the time, and its speed does not change the reliability. Near 0.80 an error of the assumed flow can move the result to the other side. An error of the traced shape can do the same, so the group should first compare the two for plausible errors, and improve the tracing instead if that matters more. The measurement of the flow must itself be tested, because an inaccurate one could replace one uncertainty by another.
10. Accuracy needs a comparison of the ratio with the wire in the same patients, with the program fixed before, and as far as possible also in patients whom the ratio would not have referred. The trial can succeed with an inaccurate ratio if the usual care refers very many patients without need, because then almost any rule that refers fewer lowers the number of unnecessary examinations. The missed narrowings would have to be counted as well.

## 11. Limits of the evidence

**In short.** The published numbers of this lecture come from a few studies, and we could read several of them only as abstracts. The patient, the loss of 22%, and the groups of 100 patients are made up. The levels are our own ordering and no official classification.

- **Abstracts only.** The network of 2016, the registry, its analysis by sex, and the results of the TARGET trial were available to us as abstracts. For TARGET we also read the published design. How the patients were selected, how the wire was used, and how many scans failed cannot be judged from them.
- **Authors testing their own work.** All nine authors of the network of 2016 gave an address at Siemens, the maker of the program, and so did four of the 17 authors of the registry. The MRI network was tested by its developers on data that were thinned afterwards, and published as a preprint. The accuracy of the program cleared in 2014 comes from a study that the company itself conducted [FDA De Novo DEN130045 (FFRCT v1.4), SUMMARY OF CLINICAL INFORMATION] and the FDA assessed.
- **Who paid for the studies.** The maker of the program paid for FORECAST (see §7). TARGET was supported by Chinese public funds [Yang et al. 2020 (TARGET design), Funding], and the comparison of two programs by a university [Li et al. 2024, Funding]. The text of PRECISE that we hold names neither a sponsor nor the program used for the ratio.
- **Is the registry prospective?** A meta-analysis lists it as a prospective study [Lian and Zhang 2025, Studies and selection], whereas the abstract does not say so. The same table names only the USA as its country, although the abstract speaks of centres in Europe, Asia, and the United States. We place the registry on level 4.
- **The estimate of the workflow combines two studies.** Reader and flow step were timed in different hospitals and years. The reader was one specialist, and the patients came with acute chest pain.
- **The changed flow is an illustration.** The two laws for the loss of pressure are extremes. The calculation leaves out the losses along the rest of the artery and the reaction of the other vessels.
- **Normal differences are assumed.** The share of 1 in 20 follows from the definition of the limits of agreement only if the differences are roughly normal and equally large for high and low values. The text of the paper does not state this.

**To remember.** Use the methods of this lecture for other studies, and not its numbers. An accuracy or a time belongs to one version of a program, one group of patients, and one hospital.

Table of evidence

| Result                                                     | Source                                                  | Kind of evidence                                                                 | Cases and check                             |
|:-----------------------------------------------------------|:--------------------------------------------------------|:---------------------------------------------------------------------------------|:--------------------------------------------|
| Learned ratio against its solver                           | Itu et al. 2016, abstract                               | authors’ own test, level 1                                                       | 87 patients, 125 narrowings                 |
| Learned ratio against the wire                             | Itu et al. 2016, abstract                               | authors’ own test, level 4                                                       | the same narrowings, 38 of them significant |
| Learned ratio and solver against the wire                  | Coenen et al. 2018, abstract                            | registry with five centres, level 4                                              | 351 patients, 525 vessels                   |
| Men and women                                              | analysis of the same registry, abstract                 | level 4                                                                          | 398 vessels of men, 127 of women            |
| Two programs on the same scans                             | Li et al. 2024                                          | retrospective, one hospital, level 1                                             | 72 patients, 216 vessels, no wire           |
| Program cleared in 2014, classical                         | FDA, decision of 2014                                   | prospective study of the maker, level 5                                          | 254 patients against the wire               |
| Ejection fraction from an artificially shortened recording | Wang et al. 2025, preprint                              | authors’ own test, level 3, split not stated                                     | 355 people, same scan and analysis          |
| Procedure with a learned ratio                             | Yang et al. 2023 (TARGET), abstract, and design of 2020 | randomised trial of a strategy                                                   | 1,216 patients, 6 hospitals, usual care     |
| Procedure with a classical ratio                           | Curzen et al. 2021 (FORECAST)                           | randomised trial of a strategy, used here for failed scans and excluded patients | 1,400 patients, usual care                  |
| Procedure with a risk score and a computed ratio           | Douglas et al. 2023 (PRECISE)                           | randomised trial of a strategy, used here for failed scans                       | 2,103 patients, usual testing               |
| Reader time and failed scans                               | Eberhard et al. 2020                                    | retrospective, one hospital, one reader                                          | 56 patients with acute chest pain           |
| Changed flow, workflow, both errors in 100 patients        | ours                                                    | calculation                                                                      | made-up values, published times             |

**To remember.** Compare the third and the fourth column of a row before the first one. A strong result with a weak check is a reason for a new study, not for a decision.

## Further reading

- Zhu et al. (2026): a review of the coronary pressure ratio from images, with solvers, networks, and mixed methods. Read the part on boundary conditions together with §3 (Zhu et al. 2026a).
- FDA, decision on a program for the ratio from CT (2014): a readable example of how an authority weighs a study, both kinds of error, and the patients who were not included (FDA De Novo DEN130045 (FFRCT v1.4)).
- Sparasci et al. (2026): a clinical review of what the pressure wire measures and when it is used (Sparasci et al. 2026).
- Lwele and Chikweto (2026): a review that separates fitting from validation for virtual hearts and vessels (Lwele and Chikweto 2026).
- cm10 in the series on computational cardiovascular modelling: how a solver is verified and validated, with a coronary artery as its example.
- Background module M8 §2, §3, §4, and §5 for agreement and correlation, for sensitivity, specificity, and predictive values, for the area under the curve, and for the division into training and test.

## References

- Baumann et al. 2019. Gender differences in the diagnostic performance of machine learning coronary CT angiography-derived fractional flow reserve -results from the MACHINE registry. https://repub.eur.nl/pub/119619/
- Bednarek et al. 2025. Artificial Intelligence based fractional flow reserve. https://journals.viamedica.pl/cardiology_journal/article/view/102635/86239
- Coenen et al. 2018 (abstract). Diagnostic Accuracy of a Machine-Learning Approach to Coronary Computed Tomographic Angiography-Based Fractional Flow Reserve: Result From the MACHINE Consortium. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/29914866?resultType=core&format=json
- Curzen et al. 2021 (FORECAST). Fractional flow reserve derived from computed tomography coronary angiography in the assessment and management of stable chest pain: the FORECAST randomized trial. https://pmc.ncbi.nlm.nih.gov/articles/PMC8648068/
- Desai et al. 2026. A Contemporary Approach to the Management of Asymptomatic Severe Aortic Stenosis. https://pmc.ncbi.nlm.nih.gov/articles/PMC13163651/
- Douglas et al. 2023 (PRECISE). Comparison of an Initial Risk-Based Testing Strategy vs Usual Testing in Stable Symptomatic Patients With Suspected Coronary Artery Disease. https://pmc.ncbi.nlm.nih.gov/articles/PMC10448364/
- Eberhard et al. 2020. Machine learning-based CT fractional flow reserve assessment in acute chest pain: first experience. https://pmc.ncbi.nlm.nih.gov/articles/PMC7487397/
- FDA De Novo database entry DEN130045. Device Classification Under Section 513(f)(2)(De Novo). https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpmn/denovo.cfm?ID=DEN130045
- FDA De Novo DEN130045 (FFRCT v1.4). DE NOVO CLASSIFICATION REQUEST FOR FFRCT V. 1.4. https://www.accessdata.fda.gov/cdrh_docs/reviews/den130045.Pdf
- Itu et al. 2016 (abstract). A machine-learning approach for computation of fractional flow reserve from coronary computed tomography. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/27079692?resultType=core&format=json
- Javid and Hosseini 2024. CT-derived Fractional Flow Reserve: How, When, and Where to use this Novel Cardiac Imaging Tool. https://pmc.ncbi.nlm.nih.gov/articles/PMC11440327/
- Li et al. 2024. CT coronary fractional flow reserve based on artificial intelligence using different software: a repeatability study. https://pmc.ncbi.nlm.nih.gov/articles/PMC11515450/
- Lian and Zhang 2025. The diagnostic performance of machine learning-based FFRCT for coronary artery disease: A meta-analysis. https://pmc.ncbi.nlm.nih.gov/articles/PMC12596863/
- Lwele and Chikweto 2026. Cardiovascular Digital Twins from Physics Based to Data Driven Approaches. https://arxiv.org/abs/2608.02135
- Sparasci et al. 2026. Invasive Coronary Physiology in Contemporary Practice: From Lesion Selection to Comprehensive PCI Guidance and Functional Phenotyping. https://pmc.ncbi.nlm.nih.gov/articles/PMC13360906/
- Wang et al. 2025c. Enabling Ultra-Fast Cardiovascular Imaging Across Heterogeneous Clinical Environments with A Generalist Foundation Model and Multimodal Database. https://arxiv.org/abs/2512.21652
- Yang et al. 2020 (TARGET design). The effect of on-site CT-derived fractional flow reserve on the management of decision making for patients with stable chest pain (TARGET trial): objective, rationale, and design. https://pmc.ncbi.nlm.nih.gov/articles/PMC7439553/
- Yang et al. 2023 (TARGET, abstract). On-Site Computed Tomography-Derived Fractional Flow Reserve to Guide Management of Patients With Stable Coronary Artery Disease: The TARGET Randomized Trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/36870065?resultType=core&format=json
- Zhu et al. 2026a. Imaging-Derived Coronary Fractional Flow Reserve: Advances in Physics-Based, Machine Learning, and Physics-Informed Methods. https://arxiv.org/abs/2602.16000
