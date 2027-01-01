# From image to a model that one can trust

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm10-verification-image-to-model/ · Version 0.18 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Zhu et al. 2026, Fractional Flow Reserve (FFR)], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture asks what has to be shown before a number calculated from an image may support a decision. It follows one made-up narrowed coronary artery from the pixels to the pressure ratio, tests the program and the mesh, compares with measurements, and adds up the errors. It closes the series with a table that leads from the image to the decision. It helps to have read Lecture 5 (§3) on narrowings, Lecture 10 (§6) on meshes, and Lecture 11 (§2) on the kinds of error. Medical knowledge is not needed. Nothing in the lecture is medical advice.*

## Introduction

A CT scan shows a narrowed artery of the heart. A program calculates how much pressure is left behind the narrowing and prints 0.85. The usual limit is 0.80, and the artery lies above it. Between the scan and this number stand an outline drawn on blurred pixels, an assumed resistance of the smallest vessels, a set of equations, a program, and a mesh. The number itself shows none of this.

The earlier lectures treated these parts one by one. This last one puts them together for a single artery and asks: **what has to be shown before a number that was calculated from an image may support a decision?**

**Running example.** The adult whom the series follows has healthy coronary arteries. This lecture therefore needs **a second made-up person**, with one narrowed coronary artery. It is 3 mm wide and narrows smoothly to 1.5 mm, which is half the diameter and a quarter of the area. The narrowing is 12 mm long. The mean pressure in the aorta is 100 mmHg. If the artery were open, 4.24 mL/s would flow through it at the highest flow that a drug can produce. The values are our assumptions and describe no patient.

**Outline.** §1 separates three words that are often mixed up: verification, validation, and calibration. §2 leads from the image to the pressure ratio and calculates by hand what a third of a pixel does to it. §3 tests the program, and §4 tests the mesh. §5 compares calculated with measured values and reads one published comparison closely. §6 adds up the errors of the example. §7 asks how much evidence a decision needs, and closes the series with a table that leads from the image to the decision.

**To remember.** A calculated number is no better than the step whose error changes it most. Ask for the evidence of every step, and do not let strong evidence for one stand in for another.

## Background

The example needs only a few facts from medicine and statistics. The physics of a narrowing is explained in Lecture 5 (§3), and the errors of numerical methods in Lecture 10. The series on physics-informed learning treats the use of the ratio in patients (hc4) and the path to clinical use (hc10).

**The pressure ratio.** A narrowing matters if it starves the muscle behind it. To test this, a thin wire with a pressure sensor is passed through it, and a drug opens the small vessels as far as possible. This state is called hyperaemia. The fractional flow reserve (FFR) compares the highest flow through the narrowed artery with the highest flow that the same artery would have without the narrowing. It is approximated by the pressure behind the narrowing, divided by the pressure in the aorta, at this highest flow [Zhu et al. 2026, Fractional Flow Reserve (FFR)]. According to a review of 2026, a narrowing is generally considered significant at a ratio of 0.80 or less [Zhu et al. 2026, Fractional Flow Reserve (FFR)]. In this lecture we simply say *pressure ratio*.

**The calculated ratio.** A model can estimate the same number from a CT scan without a wire. It needs the shape of the artery and the resistance of the small vessels behind it, which no CT scan shows. Pressure in the veins is neglected here.

**Standard deviation and bias.** Repeated estimates scatter around their mean, and the standard deviation (SD) measures this scatter. If they follow a bell curve, about 95% lie within two SDs. A *bias* is a mean that is wrong. Averaging shrinks the scatter and leaves the bias. Background module M8 §2 shows both in comparisons of two methods.

**Right and wrong classes.** If the wire says “significant” for a group of arteries, the *sensitivity* is the share of them that the model recognises. The *specificity* is the share recognised among the others. This sensitivity has nothing to do with that of Lecture 11, the influence of an input on a result. The *accuracy* is the share of all arteries for which model and wire agree on the class. M8 §3 treats these measures in full.

**To remember.** A ratio compares two pressures at the highest flow. A model that calculates it needs a shape, which the image gives with an error, and a resistance, which the image does not show and which has to be estimated.

## 1. Verification, validation, and calibration

**In short.** Verification compares a calculation with mathematics: are the equations solved correctly? Validation compares it with measurements: do the equations describe this vessel well enough? Calibration changes the model until it fits measurements, and these cannot serve as its test afterwards. Agreement between two programs is no validation.

Suppose that the model gives 0.85 for our artery and that a wire reads 0.78. The cause could be a fault in the program, a coarse mesh, a wrong diameter, a wrong resistance, equations that leave something out, or the wire. One comparison cannot tell these apart. Each word below stands for a test that removes some of the suspects.

The definitions come from engineering standards. We take them from a review of evidence from computer models (Review of in silico evidence, 2026).

**Verification** shows that a program represents its mathematical model and the solution of this model correctly [Review of in silico evidence, 2026, Verification]. It needs no patient. It has two parts: a test of the program itself, and an estimate of the numerical error of one result [Review of in silico evidence, 2026, Verification]. They are called code verification (§3) and calculation verification (§4).

**Validation** asks how closely the model describes the part of reality that is of interest [Review of in silico evidence, 2026, Validation]. The measurement on the other side is the comparator. It has errors of its own, and a validation has to examine the comparator as well as the model [Review of in silico evidence, 2026, Validation].

**Calibration** chooses parameters so that the output of the model moves closer to the measurements [Colebank et al. 2024, MODEL CALIBRATION]. The earlier lectures call this fitting, adjusting, or tuning. A guideline for cardiovascular models separates it from validation, in which observations have to be reproduced without fitting to them [Colebank et al. 2024, MODEL CALIBRATION]. Suppose that the resistance of a model is adjusted until it returns the cuff pressure. It will then return the cuff pressure, whatever else is wrong. The same model can still be tested against a quantity that was not used, for example a pressure measured by catheter.

| Activity                 | What is compared      | With what                            | Measurements needed? |
|:-------------------------|:----------------------|:-------------------------------------|:---------------------|
| Code verification        | a program             | a problem whose answer is known      | no                   |
| Calculation verification | one result            | the same result on finer meshes      | no                   |
| Calibration              | the output of a model | data that set its parameters         | yes                  |
| Validation               | a prediction          | data that did not set its parameters | yes                  |

Four activities that all end in the words “good agreement”.

### Agreement between two models

Two programs can agree and both be wrong about the patient. An early review describes a simplified flow program that agrees with a more complete one. The simplification is then justified. To speak of validation would go too far, because no experiment was involved [Roache 1997, Inadequate Error Taxonomies]. The same holds for a neural network that imitates a solver. Agreement with the solver shows that the copy is good, and nothing about the artery.

**To remember.** When a paper reports good agreement, ask two things. Is the other side a measurement? Was this measurement used to set the model? Only “yes” and “no”, in this order, make a validation.

Origin and loose use of the words

This box explains where the words come from and how they are used differently. The same early review sums them up as solving the equations correctly, and solving the correct equations [Roache 1997, Verification and Validation: Numerical versus Conceptual Modeling]. It adds that a program as such cannot be validated, only calculations made with it [Roache 1997, Verification and Validation: Numerical versus Conceptual Modeling]. Which word went with which meaning was arbitrary at first [Roache 1997, Verification and Validation: Numerical versus Conceptual Modeling].

In machine learning a *validation set* serves to choose between versions of a model. In the terms of this lecture this belongs to calibration.

A recent study of narrowed vessels says that its model was validated against two independent sources [Gamilov et al. 2026, Validation of the synthetic database]. One of them is another numerical model of symmetric narrowings, from which its pressure drop differs by 2.17% on average [Gamilov et al. 2026, Validation of the synthetic database]. Only the other one, an experiment, is a validation in the sense used here (Gamilov et al. 2026).

**To remember.** Read what was compared, and not which word was used.

## 2. From the image to the pressure ratio

**In short.** The image shows the artery on pixels that are not much smaller than its narrowest place. In our example, an outline that is too narrow by a third of a pixel lowers the pressure ratio by about 0.05. With our solver this takes the artery from 0.85 to 0.79, across the limit. The resistance of the small vessels is not in the image at all. If it is 20% lower than assumed, the ratio also falls to 0.80.

A textbook names four steps [Textbook on modelling the cardiovascular system (preview), Section 2.1 Geometric vascular data] from a scan to a mesh: taking the images, improving them, outlining the vessel, and building the mesh. The outlining is called segmentation. After these steps come the resistance behind the artery, the properties of the blood, and the solver.

### A third of a pixel, calculated by hand

Three facts are enough for a first estimate.

1.  **The narrowing takes pressure.** For the lasting loss of the jet behind the throat we use the formula of Lecture 5 (§3), which grows with the square of the flow $Q$. The friction along the wall grows with $Q$ itself. Together the loss is $\Delta p = a\,Q + b\,Q^2$.
2.  **The small vessels take the rest.** What is left behind the narrowing drives the flow through their resistance $R$, so $p_a - \Delta p = R\,Q$, where $p_a$ is the pressure in the aorta.
3.  **The ratio** is the pressure that is left, divided by the pressure in the aorta: $R\,Q/p_a$.

The first two facts give one equation for the flow:

$$
p_a = (a + R)\,Q + b\,Q^2 .
$$

**With the true diameter.** The resistance follows from the assumed flow of the open artery and is 23.6 mmHg·s/mL. For a throat of 1.5 mm, $b$ = 0.72 mmHg·s²/mL². The friction follows from the formula for a long tube (see Lecture 5 §3), applied to thin slices. It gives 0.88 mmHg·s/mL for the narrowing and 0.26 for the 20 mm of open vessel behind it, together $a$ = 1.15 mmHg·s/mL after rounding. The equation then gives a flow of 3.7 mL/s and a ratio of 0.86.

> **Calculation.** Resistance behind the artery: Area of the open artery: π × (3 mm)² ÷ 4 = 7.07 mm²; Flow without the narrowing: 7.07 mm² × 0.6 m/s = 4.24 mL/s; 100 mmHg ÷ 4.24 mL/s = 23.58 mmHg·s/mL, about 23.6

> **Calculation.** Loss of the jet for a flow of 1 mL/s: Speeds: 1 mL/s ÷ 1.77 mm² = 0.5659 m/s in the throat, and 1 ÷ 7.07 = 0.1415 m/s in the open artery; ½ × 1,060 × (0.5659 − 0.1415)² = 95.5 Pa = 0.72 mmHg

> **Calculation.** Ratio for a throat of 1.50 mm: (1.146 + 23.579) Q + 0.716 Q² = 100; Q = (−24.725 + √(24.725² + 4 × 0.716 × 100)) ÷ (2 × 0.716) = 3.657 mL/s; Behind the narrowing: 23.579 × 3.657 = 86.2 mmHg, and ÷ 100 mmHg = 0.86

**With an outline that is too narrow.** A pixel of our image is 0.4 mm wide. A third of it is 0.13 mm. The throat now measures 1.37 mm. This is 9% less, but the jet takes 1.6 times as much pressure at the same flow, and the friction 1.24 times as much. The flow falls to 3.4 mL/s and the ratio to 0.81.

> **Calculation.** A throat narrower by a third of a pixel: 0.4 mm ÷ 3 = 0.13 mm, and 1.50 − 0.13 = 1.37 mm; Area: π × (1.37 mm)² ÷ 4 = 1.47 mm², against 1.77 mm²

> **Calculation.** Growth of the two numbers: Jet: 1.160 ÷ 0.716 = 1.6; Friction: 1.422 ÷ 1.146 = 1.24

> **Calculation.** Ratio for a throat of 1.37 mm: (1.422 + 23.579) Q + 1.160 Q² = 100; Q = (−25.001 + √(25.001² + 4 × 1.160 × 100)) ÷ (2 × 1.160) = 3.448 mL/s; Behind the narrowing: 23.579 × 3.448 = 81.3 mmHg, and ÷ 100 mmHg = 0.81

A third of a pixel therefore costs 0.05 in the ratio. The effect is large because the area of the throat enters the loss of the jet squared, so the diameter enters roughly with its fourth power. It would be larger still if the flow could not react. The narrower throat lets less blood through, and less blood loses less pressure.

The formula assumes a sudden widening. For the rest of the lecture we use a small solver of our own, which follows the flow through the smooth narrowing. It assumes steady flow, a rigid wall, a round vessel, and constant viscosity, and it reads the pressure 20 mm behind the narrowing. It gives 0.85 in place of 0.86, and with the narrower throat 0.79 in place of 0.81. The change is about the same. The class is not: with the solver the artery crosses the limit of 0.80, with the formula it stops just above it.

**To remember.** Before you trust a calculated class, repeat the calculation with an outline that is a third of a pixel narrower and a third of a pixel wider. If the class changes, report the value as undecided. If it does not, repeat the test with a lower and a higher resistance before you call the value decided.

### Pixels, blur, and the rule for the edge

CT images of vessels show details smaller than 1 mm [Textbook on modelling the cardiovascular system (preview), Section 2.1.1 Acquisition of clinical images]. The X-ray image of the catheter laboratory is finer, with about 0.2 mm [Textbook on modelling the cardiovascular system (preview), Section 2.1.1 Acquisition of clinical images]. For a throat of 1.5 mm this matters. In our artificial image the pixels are 0.4 mm wide and the edge is blurred with an SD of 0.3 mm, both assumed. The throat is fewer than four pixels wide.

A usual rule places the edge where the brightness is halfway between the inside and the surroundings [Textbook on modelling the cardiovascular system (preview), Section 2.1.3 Image segmentation]. We apply it, count the bright pixels, and take the diameter of a circle with the same area.

**Figure 1.** The place of the artery on the pixels is enough to move it across the limit. Nine pixels are bright, which makes the throat 1.35 mm wide, and the ratio is 0.79. *Try:* move the grid by half a pixel. Now twelve pixels are bright, the throat measures 1.56 mm, and the ratio is 0.87. Then change the rule for the edge from 50 to 40% of the brightest pixel. *Simplified:* one round slice without noise, calcium, or motion of the heart.

Two different errors appear in this image.

- **Scatter.** Over 2,000 random positions of the grid the diameter varies with an SD of 0.07 mm.
- **Bias.** The mean is 1.42 mm and not 1.50 mm. The edge is curved, and the blur moves the halfway line inwards. Together with the scatter, this puts the artery on the wrong side of 0.80 for about a third of the positions. With the rule at 45%, which gives the right mean here, it is about one position in twelve. With the rule at 40% the mean is 1.58 mm. The choice of the rule thus shifts the result by twice the scatter. A stronger blur of 0.5 mm turns the bias round, and the mean becomes 1.60 mm.

These numbers belong to our image. Outlining by hand needs a good deal of experience [Textbook on modelling the cardiovascular system (preview), Section 2.1.3 Image segmentation], and the same person does not repeat it exactly. In one study a single user outlined the lung arteries of one healthy volunteer [1D vascular networks from segmented images, Image Analysis] five times with the same settings [1D vascular networks from segmented images, 3D Rendering]. The image was coarser than those of the heart, with voxels 5 mm long in one direction [1D vascular networks from segmented images, 3D Rendering]. The systolic pressures that a model in one dimension calculated from the five versions, with the same flow at the entrance, lay more than 15 mmHg apart [1D vascular networks from segmented images, Network Pruning]. Most of this came from the number of small branches that were drawn. With the same number in all versions, about 5 mmHg [1D vascular networks from segmented images, Network Pruning] were left.

**To remember.** Repeat the outline, and vary the rule as well. Repeating shows the scatter. Another rule shows how much the result depends on the rule. The bias shows only against something better known: an object of known size, imaged in the same way, or a finer method in the same artery.

How large the error of a real CT scan is

This box compares CT with ultrasound from inside the vessel: first in living patients, then outside the body, and last in a summary of many studies. We know the last two only from their abstracts.

Sixty patients [Noll et al. 2013, Material and methods] were examined with both methods. All had a narrowing with calcium whose importance was unclear [Noll et al. 2013, Material and methods], so they are harder cases than the average patient. In 252 cross-sections [Noll et al. 2013, Results], the smallest diameter was 2.3 mm on average by CT and 2.6 mm by ultrasound [Noll et al. 2013, Results]. The authors also divided the values of each quantity into thirds. In the third with the smallest areas, with a mean of 3.7 mm², the average area did not differ significantly, although the smallest diameter was too small by CT in every third [Noll et al. 2013, Results]. The largest diameter was too large in the third with its lowest values [Noll et al. 2013, Results], and CT showed the two rounder thirds of the channels as more oval than ultrasound did. In wider vessels the area itself was too small by CT [Noll et al. 2013, Discussion]. The single areas did differ, with a scatter of more than 70% of the area [Noll et al. 2013, Discussion]. The study does not say how this number is defined. Its plots show two standard deviations to each side. If the 70% are meant in this way, the SD of the area is about 35%, and that of the diameter about 17%. If they are the whole distance from two SDs below to two SDs above the mean, the diameter still has an SD of about 9%. If they are the distance between the two most extreme of about 84 values, it is about 7%, or 0.11 mm. We carry these percentages over from channels that are 2.2 mm wide on average to one of 1.5 mm, which is an assumption. The error of the ultrasound is contained in these numbers, and the patients were enrolled from 2009 to 2011, so newer scanners may do better.

> **Calculation.** From the scatter of the area to that of the diameter: The area grows with the square of the diameter, so a small error of the diameter is half as large in per cent; 70% to each side as two SD: 35% of the area, 17.5% of the diameter, 0.26 mm of 1.5 mm; 70% as the full width of four SD: 17.5% of the area, 8.8% of the diameter, 0.13 mm of 1.5 mm

Nine human coronary arteries were scanned after death and compared with ultrasound from inside the vessel, in 284 cross-sections [Stolzmann et al. 2012 (abstract), ¶4]. By ultrasound, plaque filled 63.7% of the vessel area on average. CT overestimated this share by 10 ± 10% [Stolzmann et al. 2012 (abstract), ¶4]. If the surplus of plaque comes entirely from the open channel, the channel appears 9 or 15% too narrow, depending on how the 10% are meant. For a throat of 1.5 mm this would be 0.14 or 0.22 mm. The assumption is ours, and hearts that beat were not part of the study. The surplus was larger with small or one-sided plaques and with calcium [Stolzmann et al. 2012 (abstract), ¶4].

> **Calculation.** What 10% more plaque would mean for the diameter: Open share of the vessel by ultrasound: 100 − 63.7 = 36.3%; Read as ten points more plaque: 26.3%, and √(26.3 ÷ 36.3) = 0.85; Read as a tenth more plaque: 100 − 70.1 = 29.9%, and √(29.9 ÷ 36.3) = 0.91; At 1.5 mm: 0.22 or 0.14 mm too narrow

A summary of 42 studies with 1,360 patients found no significant difference between CT and ultrasound in the area of the channel [Fischer et al. 2013 (abstract), ¶4]. This is a statement about the average. An average of zero is compatible with an error of a third of a pixel in every single artery, half of them in each direction.

**To remember.** For a decision on one artery, ask for the scatter of the single measurements. “No significant difference on average” does not contain it. In the narrow arteries of the first study, no significant difference was found in the average area, and the single values scattered widely.

### The resistance that no image shows

At the place where the image ends, the model needs a resistance. To measure it, one would need invasive measurements that are hard to carry out [Textbook on modelling the cardiovascular system (preview), Introduction]. Models therefore estimate it, commonly from the diameters of the vessels or the volume of the heart muscle [Zhu et al. 2026, 3D Navier-Stokes Equations, ‘Resistance BC’]. A review calls the conditions at the outlets in many cases the most influential and least certain part [Zhu et al. 2026, 3D Navier-Stokes Equations, ‘Outlet BC’] of such models.

In our artery, a resistance 20% lower than assumed lets more blood through the narrowing, and the ratio falls from 0.85 to just below 0.80. With a resistance 25% higher it is 0.89. The shape is the same in all three cases.

How much does this resistance differ between people? The lecture hc4 of the series on physics-informed learning (section 1) reports a measurement in 108 patients of one hospital who had no narrowing above 50% in the artery examined. The middle half of them lay between 19% below and 20% above the median. If the values follow a bell curve on a logarithmic scale, this is an SD of about 29%. The median, 22.3 mmHg·s/mL, is close to our assumed 23.6. The measured spread is thus larger than the 20% that we assume in §6. It is, however, the spread between people, and not the error of a program that knows something about the patient. It also contains the error of the measurement.

> **Calculation.** Standard deviation that belongs to the measured range: Middle half of the patients: 302 to 444 Wood units; On a logarithmic scale: ln(444 ÷ 302) = 0.39; The middle half of a bell curve is 1.35 standard deviations wide: 0.39 ÷ 1.35 = 0.29, about 29%

How much of the spread an estimate from vessel size and muscle mass removes is not settled. A second study told in hc4 (§1), with 654 patients, still found a wide spread for each gram of muscle, with the errors of the measurement in it. It is also a warning against our simple model: patients with a much higher resistance did not have a higher ratio, although their narrowings were equally severe on average and the calculation then predicts it. Pressure and flow were, however, not measured at the same time.

The form of the condition matters as much as its value. If a fixed flow is prescribed in place of a resistance, nothing lets the flow fall as the throat narrows, and the loss grows much faster.

| Throat diameter (mm)         | 1.1  | 1.3  | 1.4  | 1.5  | 1.6  | 1.9  |
|:-----------------------------|:-----|:-----|:-----|:-----|:-----|:-----|
| Ratio, resistance kept       | 0.64 | 0.76 | 0.81 | 0.85 | 0.88 | 0.94 |
| Ratio, flow kept at 3.6 mL/s | 0.38 | 0.70 | 0.79 | 0.85 | 0.89 | 0.95 |

Pressure ratio of the example for two conditions behind the same artery (our solver).

**To remember.** A calculated ratio is a statement about a shape and an assumed resistance. Ask for both, and ask how the second was obtained in this patient.

Where the pressure is read, and what the solver leaves out

This box lists two choices that also change the number. The first is the place. Behind the throat the pressure returns slowly. At a flow of 3.6 mL/s the solver gives a loss of 17.4 mmHg if the pressure is read 5 mm behind the narrowing, 15.0 mmHg at 20 mm, and 13.8 mmHg at 40 mm. A wire has to be read at the same place as the model.

The second is the set of equations. The solver takes the pressure as uniform in every cross-section, neglects friction in the direction of the flow, and marches from slice to slice. Where the blood near the wall flows backwards, it switches off the transport by this backward stream. Without this common device the march would break down. A bend, a side branch, a narrowing on one side, a beating heart, and an irregular jet are not included. We have therefore also solved the full steady equations for the same round shape. The loss is then 15.3 in place of 15.0 mmHg, and the ratio falls by 0.002.

**To remember.** State the place where the pressure is read together with the ratio. In this example it matters more than the choice between the two solvers.

## 3. Is the program right?

**In short.** A program is tested on problems whose answer is known. Such a test finds only faults in the parts of the program that the problem uses. We built two faults into our solver. In a straight tube both versions look perfect. In a tube that narrows, one of them converges slowly and the other to a wrong answer.

Three versions of our solver compete. The first is the correct one. In the second, one difference along the vessel is less accurate than intended, as happens when a simple formula from an early stage is left in the program. In the third, one term forgets that the radius changes along the vessel, a plausible slip in a derivation.

**Test 1: a straight tube.** The exact answer is known there: a parabolic profile and a constant fall of pressure (see Lecture 2 §1, and §5 for what such a test proves). All three versions reproduce it, with the same errors, which fall to a quarter whenever the spacing is halved. A report on the third version could truthfully state that it was “verified against Poiseuille flow”. The test cannot see the faults, because in a straight tube nothing changes along the way.

**Test 2: an invented answer.** Now we choose the answer first: any smooth pressure, and any smooth velocity that carries the same flow through every cross-section of a tube that narrows. They do not solve the equations. Inserted into them, they leave a remainder. This remainder is given to the program as an additional force. With this force, and with the invented velocity at the entrance, the invented fields are the exact solution, and the error of the program can be measured. This is the method of manufactured solutions (background module M2 §11). The fields need not look like blood flow. They must use every term that is to be tested.

The result is judged by the observed order. An order of 2 means that half the spacing leaves a quarter of the error, an order of 1 that it leaves half, and an order of 0 that the error does not shrink.

| Version                                | Order in the straight tube | Order with the invented answer | What it means                            |
|:---------------------------------------|:---------------------------|:-------------------------------|:-----------------------------------------|
| Correct                                | 2.0                        | 2.0                            | works as designed                        |
| Simple difference left in              | 2.0                        | 1.0                            | converges, but more slowly than designed |
| Term with the change of radius missing | 2.0                        | 0.0                            | converges to a wrong answer              |

Orders of the pressure for three versions of our solver, from the meshes with 80 and 160 cells across the radius.

**Figure 2.** The invented answer separates three versions that the straight tube cannot tell apart. *Try:* switch to the straight tube. The three curves fall on top of each other, and their points are drawn side by side. *Simplified:* both tests use equations without units, at a Reynolds number of 100 formed with the radius and the mean speed.

The second version is instructive. Its error shrinks steadily, and a plot of falling errors looks reassuring. Only the comparison with the designed order reveals that something is wrong.

Passing both tests says that the program solves its equations, as far as the tests use them. Backward flow, for example, needs a test of its own (last box of this section). Whether these equations describe a coronary artery is a different question, and §5 takes it up.

**To remember.** Ask of every test which terms of the equations it uses. A program for narrowed arteries that was tested only in a straight tube is untested where it matters. Compare the observed order with the designed one, not only the errors with each other.

An invented answer for one line

This box shows the method on the smallest possible example. The equation is $u' = -u$, and the invented answer is $u = \sin x$. Its derivative is $\cos x$ and not $-\sin x$, so it does not solve the equation. It does solve $u' = -u + s$ with the additional force $s = \cos x + \sin x$. A program for the first equation is run with this force, from the invented value at the start, and its result is compared with $\sin x$ at every point.

**To remember.** The method works for any equation that can be written down, because the answer is chosen and the force follows.

Blood that flows backwards

This box tests the part of the solver that the invented field above never uses. That field flows forwards everywhere, but behind the throat of our artery the blood near the wall flows backwards. There the solver switches off the transport by the backward stream (box in §2). A second invented field has backward flow at the wall, up to three quarters of the mean speed. If the switch counts as part of the equations, the correct version reproduces the field with an order of 2.0. Measured against the equations without the switch, the error does not fall at all.

The program thus does what was intended. The intention itself changes the equations, and no finer mesh undoes this.

**To remember.** A test of a program can confirm that a simplification is programmed as intended. The size of its effect has to be found by solving the problem without it.

## 4. Is the mesh fine enough?

**In short.** A correct program still makes an error that depends on the mesh, and results on several meshes show how large it is. “It changed by less than 1%” is weaker than it sounds: by our calculation, 2 to 4% can be left if the number of elements was doubled in three dimensions. A small mesh error also says nothing about faults. A version of our solver with a missing term has a mesh error of 0.03% and a pressure loss that is wrong by a factor of five.

For a real artery no exact answer exists. The calculation is therefore repeated on finer meshes, and the changes show what is still missing.

### Three meshes for our artery

At a flow of 3.6 mL/s the pressure loss of our artery is 15.125, 15.057, and 15.042 mmHg with 20, 40, and 80 cells across the radius. Each change is about a fifth of the one before. If this continues, only 0.004 mmHg are missing on the finest mesh, or 0.03% with the usual safety factor.

> **Calculation.** Error left on the finest mesh: Changes: 15.125 − 15.057 = 0.068 mmHg, and 15.057 − 15.042 = 0.015 mmHg; 0.068 ÷ 0.015 = 4.5, close to 2² = 4 for a second-order method. With unrounded values the ratio is 4.6, an order of 2.2; Left on the finest mesh: 0.015 ÷ (4.6 − 1) = 0.004 mmHg; With the safety factor: 1.25 × 0.004 ÷ 15.04 = 0.03%

The safety factor belongs to the grid convergence index, which turns the last change into an error band (M2 §11). The band rests on experience and is no guarantee. Here a much finer mesh confirms it. In the ratio, the step from 20 to 80 cells changes 0.0006. The position of the pixels in §2 changed 0.08. A finer mesh would be wasted effort.

Each reported quantity needs its own check, as Lecture 10 (§6) demands. In the same runs the strongest backward friction on the wall behind the throat has an error band of 0.3%, ten times that of the pressure loss. For the largest friction on the wall, no band can be calculated: 107.82, 107.83, and 107.95 Pa. The second change is larger than the first, so the values do not yet approach a limit in an orderly way, although they lie within 0.2% of each other.

### What “less than 1%” leaves

Many studies refine a mesh until the result changes by less than 1%. The change is not the error. How much is left depends on two things: how much finer the last mesh was, and the order $p$ of the method. If the spacing shrinks by a factor $r$, the error left on the finer mesh is

$$
\text{error left} = \frac{\text{last change}}{r^{\,p} - 1}.
$$

“Twice as many elements” sounds like a large step. In three dimensions it divides the spacing only by 1.26. After a last change of 1%, a second-order method then still has an error of 1.7%, and a first-order method one of 3.8%. If the coarser of the two meshes is kept because the finer one “brought nothing new”, its error is larger by the change itself: 2.7 and 4.8%. If the spacing is really halved, the same 1% leaves 0.3 or 1%. The better answer has a price: eight times as many elements and, with the time step reduced as well, about sixteen times the work (see Lecture 10 §6).

> **Calculation.** Error left after a last change of 1%: Twice as many elements in three dimensions: spacing smaller by 2^(1/3) = 1.26; Second-order method: 1% ÷ (1.26² − 1) = 1.7%; First-order method: 1% ÷ (1.26 − 1) = 3.8%

> **Calculation.** The same change after halving the spacing: Second-order method: 1% ÷ (2² − 1) = 0.3%; First-order method: 1% ÷ (2 − 1) = 1%

| Last change of 1% after | Second-order method | First-order method |
|:------------------------|:--------------------|:-------------------|
| Twice as many elements  | 1.7%                | 3.8%               |
| Half the spacing        | 0.3%                | 1%                 |

Error left on the finer mesh (ours). The formula assumes that the error already shrinks in an orderly way.

A published study shows the usual practice. The number of elements was doubled until the pressure changed by less than 1% [Gamilov et al. 2026, Synthetic database of pressure drops across stenoses]. This was done in a vessel without a narrowing [Gamilov et al. 2026, Synthetic database of pressure drops across stenoses], and for the narrowest vessels only some cases were checked [Gamilov et al. 2026, Synthetic database of pressure drops across stenoses]. In the narrowing, the mesh was made denser in the same proportion as the radius became smaller, and the authors state an accuracy of 1% [Gamilov et al. 2026, Synthetic database of pressure drops across stenoses] after this check. The text does not give the order that was observed, nor how the 1% follow from the changes. If they are the last change after a doubling of the elements, the error left could be 2 to 4% by our formula.

**To remember.** Report the change together with the factor by which the spacing shrank, and convert it into the error left. This needs the observed order, which takes at least three meshes. With two, the order is only assumed. Do the study in the narrowest case, for the quantity that you report.

### A wrong program with a tiny mesh error

**Figure 3.** The version with a missing term settles as neatly as the correct one, at 2.9 in place of 15.0 mmHg. Its error band is 0.03%. *Try:* switch to the correct version, and then to the simple difference. The last has a band of 2.2% and a true error of 1.7%, so its band is honest. *Simplified:* flow fixed at 3.6 mL/s, meshes of 20, 40, and 80 cells across the radius.

The three meshes measure how far the program is from its own limit. They cannot know that this limit is wrong. For this reason the test of §3 comes first.

The mesh is one numerical setting among several. The time step, the stopping rule of the iterations, and the length of the vessel in front of and behind the narrowing are tested in the same way, one at a time.

**To remember.** First test the program on a known answer, then the mesh on your problem. In the opposite order, a small mesh error can hide a wrong program.

## 5. Against measurements

**In short.** Only a measurement that was not used to build the model can test the model. One patient decides little, because the outline, the resistance, and the wire all scatter. Many patients show a common bias and the size of the scatter. The accuracy that comes out belongs to the model and to the group. In our artificial groups the same model is right in 80% of the vessels of one group and in 64% of the other.

### One published comparison, read closely

Several programs calculate the pressure ratio from CT scans. How well they do is the subject of hc4 (§3) and hc10 (§2) in the series on physics-informed learning. Here a single study serves as reading practice. It stands in a review by the regulator of the United States (US regulator, review DEN130045). We neither judge the program nor recommend its use. The following questions fit any validation.

| Question                                   | Answer in this study                                                                                                                                                                                                                                                                                                                                                                                                                                                       | What follows                                                                                                                                                                                                    |
|:-------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| What was compared with what?               | the class from the calculated ratio with the class from the ratio measured by wire [US regulator, review DEN130045, HeartFlowNXT]                                                                                                                                                                                                                                                                                                                                          | a real validation, with a comparator that has its own error                                                                                                                                                     |
| How many, and what counts as one?          | 484 vessels [US regulator, review DEN130045, HeartFlowNXT] in 254 patients [US regulator, review DEN130045, HeartFlowNXT]                                                                                                                                                                                                                                                                                                                                                  | two vessels of one patient are not independent, so the study is smaller than 484 suggests                                                                                                                       |
| In whom?                                   | patients who were already due for a catheter examination, 1.2% of them Hispanic and none Black [US regulator, review DEN130045, HeartFlowNXT]. The review therefore also looked at an earlier study with 11% Hispanic and 4% Black patients [US regulator, review DEN130045, HeartFlowNXT] and states that the performance was maintained at calcium scores (a measure of the calcium in the coronary arteries) below 1,000 [US regulator, review DEN130045, HeartFlowNXT] | the review itself finds it unclear whether the results hold for a wider population [US regulator, review DEN130045, BENEFIT/RISK DETERMINATION] than patients with symptoms who are due for such an examination |
| Who is missing?                            | 276 patients were enrolled [US regulator, review DEN130045, HeartFlowNXT], so 22 were not analysed. The review gives no reason                                                                                                                                                                                                                                                                                                                                             | if hard cases drop out, the result looks better than practice                                                                                                                                                   |
| Who did it?                                | the maker of the program [US regulator, review DEN130045, SUMMARY OF CLINICAL INFORMATION], with the wire data reviewed by an independent laboratory [US regulator, review DEN130045, HeartFlowNXT]                                                                                                                                                                                                                                                                        | an interest on one side, a safeguard on the other                                                                                                                                                               |
| Which goal was set, and by whom?           | at least 65% sensitivity and 55% specificity, set by the maker [US regulator, review DEN130045, HeartFlowNXT] and not agreed with the US regulator, because the study was carried out abroad [US regulator, review DEN130045, HeartFlowNXT]                                                                                                                                                                                                                                | both were clearly reached, which the review calls acceptable [US regulator, review DEN130045, HeartFlowNXT], but in general, reaching a goal says little until the goal is justified                            |
| What came out, with which uncertainty?     | per vessel, a sensitivity of 83.5% with a lower limit of 75.3% [US regulator, review DEN130045, HeartFlowNXT] and a specificity of 85.8% with a lower limit of 81.5% [US regulator, review DEN130045, HeartFlowNXT]                                                                                                                                                                                                                                                        | about one vessel in six or seven is put in the wrong class                                                                                                                                                      |
| Are the values right, or only the classes? | the calculated values were not found to follow the measured ones precisely over the whole range [US regulator, review DEN130045, HeartFlowNXT]                                                                                                                                                                                                                                                                                                                             | a correct class does not make the number behind it correct                                                                                                                                                      |

Eight questions to a validation. The limits are one-sided 95% limits.

The questions look for weak points. The review also calls the study well designed and well conducted [US regulator, review DEN130045, BENEFIT/RISK DETERMINATION] and says that the program compared favourably with other available technologies [US regulator, review DEN130045, BENEFIT/RISK DETERMINATION].

An earlier study with 252 patients [US regulator, review DEN130045, DeFACTO Study] had found 90% sensitivity and only 54% specificity [Zhu et al. 2026, Representative diagnostic benchmarks]. Two traps lie in a comparison of the two. The earlier shares count patients and those in the table count vessels. And between the studies both changed, the software [US regulator, review DEN130045, HeartFlowNXT] and the patients. The gain cannot be credited to one of them.

Excluded images need special attention. A review states that leaving out poor images makes the published accuracy look better than practice [Zhu et al. 2026, Study design and bias (selection bias, reference standards)]. Poor quality led to rejection in 2.9% of the scans of a registry and in 8.4% of a series of consecutive patients [Zhu et al. 2026, CT-FFR].

**To remember.** Put the eight questions to every validation before you read its accuracy. An accuracy without the group, the unit, and the exclusions cannot be compared with another.

### What one patient can show

The wire is not the truth either. Its reading depends on how well the drug opened the vessels, on drift of the sensor, and on the place of the wire [Zhu et al. 2026, Reference standards and endpoint definition]. A wire in a narrow place can itself raise the pressure loss by up to 20% [Buoso et al. 2019, Section 1 Introduction], depending on the vessel and the flow. This stands in the introduction of a paper on a model, which cites two earlier works that we have not read (Buoso et al. 2019). For the difference of two pressures, a review of work on the aorta reports an SD of about 5 mmHg in a laboratory model, and expects twice as much in the living body [Nolte and Bertoglio 2022, Catheterization (invasive)]. In the papers we hold, we found no such value for coronary wires.

If the errors of the mesh, of the inputs, and of the measurement are independent, their squares add up to the square of the SD that one should expect for the difference:

$$
u = \sqrt{u_\text{mesh}^2 + u_\text{inputs}^2 + u_\text{measured}^2}.
$$

For our artery the mesh contributes 0.0006 and the inputs 0.053 (§6). With 5 mmHg for the measurement, $u$ is 0.07, and the calculated and the measured ratio may differ by 0.15 without any fault in the equations. With 10 mmHg it is 0.23. The 0.78 that the wire read in §1 differs from the calculated 0.85 by only 0.07. This speaks neither for the equations nor against them.

> **Calculation.** Expected difference between calculation and measurement: Ratio of a pressure error of 5 mmHg: 5 ÷ 100 = 0.05; √(0.0006² + 0.053² + 0.05²) = 0.073, and twice this is 0.15; With 10 mmHg: √(0.053² + 0.10²) = 0.11, and twice this is 0.23

A single patient therefore seldom settles anything. In many patients the independent scatter averages out, and a common bias becomes visible. Its cause does not: the equations, the rule for the edge, the assumed resistance, or the wire could each produce it.

**To remember.** Before a comparison, calculate the difference that the known errors alone would explain. For one patient, only a larger one points to an error that is not yet in the list. For a group, compare the mean difference with its own uncertainty, which is much smaller.

### The accuracy of a model depends on the group

An artery with a ratio of 0.50 is hard to misjudge, and one with 0.79 is easy to misjudge. A group with many ratios near 0.80 therefore gives a lower accuracy, although the model is the same.

**Figure 4.** Ratios close to the limit are often put in the wrong class. In this group they are, and the model is right in 64% of the vessels. *Try:* widen the spread of the group from 0.06 to 0.20. The accuracy rises to 80%, and nothing about the model has changed. *Simplified:* artificial vessels whose true ratios follow a bell curve cut at 1. The calculated ratio is 0.02 too low on average, and the difference between calculation and wire has an SD of 0.11.

| Artificial group | True ratios: centre, SD | The model is right in | Interval for a study of 250 vessels | “Never significant” is right in |
|:-----------------|:------------------------|:----------------------|:------------------------------------|:--------------------------------|
| Wide             | 0.80, 0.20              | 80%                   | 75 to 84%                           | 41%                             |
| Narrow           | 0.80, 0.06              | 64%                   | 58 to 70%                           | 50%                             |

The same model in two artificial groups (ours, not a published result). Centre and SD describe the bell curve before it is cut at 1. In the wide group the mean is then 0.74 and the SD 0.16. The intervals are 95% intervals for independent vessels.

The two intervals do not overlap. A reader who saw only the accuracies would conclude that one study tested a better model. The last column gives the result of a rule that looks at nothing and calls every vessel “not significant”. The opposite rule, which calls every vessel significant, is right in 59% of the wide group, and there it is the harder one to beat. An accuracy has to be read against the better of these two rules, because one of them is right very often if nearly all vessels of a group belong to the same class. For a published group with 69%, see hc10 (§2).

> **Calculation.** 95% intervals (Wilson) for a study of 250 independent vessels: 200 of 250 right, 80%: 75 to 84%; 160 of 250 right, 64%: 58 to 70%

**To remember.** Ask for the distribution of the measured ratios next to every accuracy, and for the accuracy of the better of the two rules that always give the same answer. Compare two models only in the same group.

Comparisons in the laboratory and in the aorta

This box gives three more comparisons, each of which answers a different question.

**A network of silicone tubes.** Pressure and flow of a model with one dimension were compared with measurements at 70 places [Alastruey et al. 2011, Results]. The parameters were measured separately and not fitted [Alastruey et al. 2011, Introduction], apart from the shape of the velocity profile, which was assumed. With a wall that also dissipates energy, the average error was 2.5% for pressure and 10.8% for flow [Alastruey et al. 2011, Results]. The authors attribute the larger error of the flow to its less certain measurement [Alastruey et al. 2011, Discussion]. This tests equations and program under known conditions. It does not test an outline from an image.

**A narrowed tube in the laboratory.** A calculation in three dimensions differed by 3.55% on average [Gamilov et al. 2026, Validation of the synthetic database] from the pressure drops measured in one narrowed tube, with distilled water as the fluid [Gamilov et al. 2026, Validation of the synthetic database]. The authors built a neural network on such calculations, and they say that this approach still has to be validated with data from patients [Gamilov et al. 2026, Discussion].

**A narrowed aorta.** Here the model was tuned to one measurement, the cuff pressure, and tested against another, the catheter. The lecture hc5 (§2) of the series on physics-informed learning tells the results.

**To remember.** A laboratory test isolates the equations, a study in patients tests all steps at once. A model for patients needs both, because the second cannot tell which step failed.

## 6. A budget of errors

**In short.** Every source of error is translated into its effect on the final number, and then the effects are compared. In our artery, with the errors that we assume, the resistance (0.043) and the diameter (0.030) dominate, while the viscosity (0.001) and the mesh (0.0006) hardly count. The order of the first two depends on how well each is known. With the scatter of the diameter that one study of difficult arteries suggests, the diameter can come first. A budget of the inputs says nothing about what the equations leave out.

We give our artery uncertain inputs. The diameter has an SD of 0.08 mm, close to the scatter in §2. For the resistance behind the artery we assume 20%, and for the viscosity 10%. Then 20,000 artificial copies of the artery are drawn, each with its own values, and the ratio is calculated for each one.

| Source                            | Assumed SD | SD of the ratio from this source alone |
|:----------------------------------|:-----------|:---------------------------------------|
| Resistance behind the artery      | 20%        | 0.043                                  |
| Diameter of the throat            | 0.08 mm    | 0.030                                  |
| Viscosity of the blood            | 10%        | 0.001                                  |
| Mesh with 20 in place of 80 cells |            | 0.0006                                 |
| All inputs together               |            | 0.053                                  |

Budget of the example (our solver). The value of the mesh is a difference and not an SD.

Independent parts add as squares. The larger part therefore dominates more than the table suggests: the resistance contributes about two thirds of the sum of squares, and the mesh about 0.01%. Together the result is 0.84 ± 0.05. For 95% of the copies the ratio lies between 0.72 and 0.93, and for one in five it is 0.80 or less.

> **Calculation.** Sum of the independent parts: √(0.043² + 0.030² + 0.001²) = 0.052, and 0.053 in the full calculation, in which the parts also act on each other; Share of the resistance in the sum of squares: 0.043² ÷ (0.043² + 0.030²) = 67%

> **Calculation.** Share of the mesh in the sum of squares: (0.0006 ÷ 0.053)² = 0.01%

**Figure 5.** The resistance and the diameter carry the uncertainty of the ratio. The viscosity and the mesh are barely visible. *Try:* set the uncertainty of the resistance to 29%, the spread that was measured between people (§2). About one copy in four then lies at or below 0.80. Then set it to 10%, and the diameter becomes the largest source. *Simplified:* 12,000 copies per state, so the last digit can differ from the table, independent errors, no error of the equations.

### Where the next effort belongs

The budget is a plan of work. Here a better estimate of the resistance pays most, and a finer mesh pays nothing. The plan changes with the numbers. If the resistance is known to better than about 14%, or the diameter only to 0.12 mm, the diameter comes first. With 29%, our estimate in §2 from the measurements that hc4 (§1) reports, the resistance alone gives 0.063, and all inputs together 0.070. The one study in patients that we could read, on arteries with calcium, suggests a diameter SD of roughly 0.11 to 0.26 mm for our throat, depending on how its scatter is read (box in §2). Beside a resistance known to 20%, the diameter is then level with it or comes first. Beside one known to 29%, it comes first only above about 0.17 mm. A statement such as “the outlet dominates” is therefore a statement about assumed ranges, as Lecture 11 (§4) shows in general.

The budget also takes the errors as independent. If the resistance is estimated from the widths of the vessels, the outline enters both. An outline that is 0.08 mm too narrow at the throat alone lowers the ratio from 0.85 to 0.82. If it is too narrow by this amount everywhere, and the resistance is taken to grow with the inverse third power of the width of the open vessel, the ratio is 0.84, because the two errors partly cancel (our solver). Lecture 11 (§4) shows such a cancellation for flow and resistance.

A bias needs a separate line. The rule for the edge in §2 makes the throat 0.08 mm too narrow on average. Ten observers who follow the same rule all make this error, and their mean keeps it. In the budget, such a shift moves the centre of all copies: with it, almost 40% lie at or below 0.80 in place of 20%.

**To remember.** Write the budget before you refine anything, with a separate line for every suspected bias. Then improve the largest entry that can be improved.

The formula of §2 gives 0.003 for the viscosity in place of 0.001. This changes no conclusion (box below).

Different answers for the viscosity

This box explains why our methods give different values for the viscosity. In the formula of §2, 10% more viscosity lowers the ratio by 0.003. In the solver it is 0.001. In the formula only the friction depends on the viscosity, and the loss of the jet does not. In the solver a second effect works against the first. A more viscous jet mixes sooner with the blood around it, so more pressure has returned at the place where it is read. This effect removes about half of the additional loss at a fixed flow: down to the throat the pressure falls by 0.39 mmHg more, but 20 mm behind the narrowing only 0.19 mmHg more are lost. It holds for the steady, orderly jet of our example and for this reading place. The full steady equations, without the simplifications of the solver, give 0.0015. We therefore use the value of the solver. All three values are far below those of the resistance and the diameter, so the choice changes no conclusion.

**To remember.** If two methods disagree on a small entry, find out why, and check whether the larger value would change the decision. If not, move on.

### What the budget leaves out

The formula and the solver differ by only 0.013 in the ratio. This is no comfort, because both assume a round vessel, steady flow, and a rigid wall. Simulations with fewer assumptions have found losses about 1.5 to 2 times as large as the formula for the jet (see Lecture 5 §3). With 1.5 times the loss of the jet, about the factor reported there for coronary arteries, the formula would give 0.83 in place of 0.86. The larger factor comes from a wider tube and already contains the friction, which our formula adds separately. Applied to the jet alone it would give 0.80, which overstates the effect. Lecture 11 (§2) calls the remaining difference between a model and reality the model discrepancy. No variation of the inputs reveals it. Only a comparison with measurements does.

How large the error of the equations might be

This box uses a published simulation to get a feeling for the missing entry. It is no validation, because it compares models with a model. The published tube has the width of a small carotid artery and loses 75% of its area [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery]. The flow pulsates, the wall moves, and behind the throat the flow is irregular and no longer symmetric [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery]. We read the largest flow, 13.6 mL/s, from a plot and used it in our three steady calculations. Lecture 5 (§3) compares the same simulation with the loss of the jet alone, 8.3 mmHg. The formula used here adds the friction.

| Largest pressure difference       | Published simulation                                                                           | Full steady equations | Our solver | Formula   |
|:----------------------------------|:-----------------------------------------------------------------------------------------------|:----------------------|:-----------|:----------|
| 1.5 cm on each side of the throat | 15.7 mmHg [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery] | 14.5 mmHg             | 13.3 mmHg  | 9.1 mmHg  |
| Inlet to outlet                   | 13.2 mmHg [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery] | 10.5 mmHg             | 9.5 mmHg   | 10.2 mmHg |

The published values are 1.2 and 1.4 times those of our solver (Figueroa et al. 2006). If the true loss of our coronary artery were larger by the same factors, its ratio would be 0.83 or 0.81 in place of 0.85. This is an illustration and no estimate. The published flow is faster in the throat, and the numbers in the paper are not fully consistent: the stated Reynolds number belongs to a higher speed than the plotted flow.

**To remember.** The error of the equations can be as large as that of the diameter. Leave a line for it in the budget, and write “unknown” there as long as no measurement exists.

## 7. Evidence for a decision

**In short.** How much evidence is enough depends on the decision. A model that is read together with other tests needs less than a model that decides alone. The evidence must come from people, vessels, and images like those in front of us. The closing table lists what each step from the image to the decision proves, and what it leaves open.

### The question, the role of the model, and the risk

The assessment starts from the decision and not from the model. A widely used framework for medical devices, the standard ASME V&V 40, orders it in four steps. We know the standard only through the review of §1 (Review of in silico evidence, 2026).

1.  **The question.** Which question or decision [Review of in silico evidence, 2026, Question of interest] is to be answered? This is the question of interest.
2.  **The role.** What exactly does the model contribute to the answer? The statement that fixes this role is the context of use.
3.  **The risk.** What happens if the model is wrong? The model risk grows with the weight of the model among all the evidence [Review of in silico evidence, 2026, Model risk] and with the harm that a wrong decision does [Review of in silico evidence, 2026, Model risk].
4.  **The evidence.** How strict verification and validation have to be follows from the risk [Review of in silico evidence, 2026, Assessing the credibility of in silico evidence]. *Credibility* is the trust in the predictions for this role [Review of in silico evidence, 2026, Model credibility], and not for the model in general.

For our artery with its calculated 0.85, compare two roles. **Role A:** the ratio is read together with the symptoms, the scan, and other tests, to decide who needs a measurement with a wire. **Role B:** the ratio alone decides whether the narrowing is treated. The model is the same, and so is the harm of a missed narrowing. In role B nothing stands between the error of the model and the patient.

The regulator’s review of §5 describes both kinds of harm. A false alarm can lead to an unnecessary catheter examination or treatment [US regulator, review DEN130045, BENEFIT/RISK DETERMINATION], and a miss to an important narrowing that stays untreated [US regulator, review DEN130045, BENEFIT/RISK DETERMINATION]. The result is meant to be used along with the history, the symptoms, and other tests [US regulator, review DEN130045, INDICATIONS FOR USE], which corresponds to role A.

What does a validation say about one value of 0.85? An early study of 2011, conducted by the maker of the program of §5 with an earlier version of it [US regulator, review DEN130045, SUMMARY OF CLINICAL INFORMATION], compared 159 vessels of 103 patients [Zhu et al. 2026, References] and found a difference to the wire of −0.022 on average, with an SD of 0.116 [Zhu et al. 2026, References]. If the differences follow a bell curve, are alike for all calculated values, and mean “calculated minus measured”, the wire would show 0.80 or less in about 27% of the vessels with a calculated 0.85. With the opposite sign it would be 40%, and the text that we read does not state the sign. For role B, more than one decision in four to leave such an artery alone would contradict the wire.

> **Calculation.** Share of such vessels at or below 0.80 by the wire: The study: calculated minus measured −0.022 on average, with a standard deviation of 0.116; The wire is then expected at 0.85 + 0.022 = 0.872. The limit is (0.872 − 0.80) ÷ 0.116 = 0.62 standard deviations lower, and a bell curve has 27% below it; If the difference was measured minus calculated: 0.828, 0.24 standard deviations, and 40%

This share again depends on the group. In artificial groups with the errors of Figure 4 and an SD of 0.06, we counted the vessels with a calculated ratio near 0.85. The wire shows 0.80 or less in 6% of them if the group is centred at 0.90, in 40% at 0.80, and in 85% at 0.70. The same printed number means different things in different clinics.

**To remember.** Write down the question, the role of the model, and the harm of a wrong answer before you look at any accuracy. Decide then, and not afterwards, which error you would accept.

### The range that the evidence covers

Applicability asks how relevant the validation is for the intended role [Review of in silico evidence, 2026, Assessing the credibility of in silico evidence]. A model can be validated in one range and used in another [White paper on credibility of cardiovascular models, Key notions in model V&amp;V]. In the review of §5, vessels narrower than 1.8 mm are greyed out in the result [US regulator, review DEN130045, LIMITATIONS], and the specificity may be lower if the arteries contain very much calcium [US regulator, review DEN130045, LIMITATIONS].

For a new patient, compare at least these with the validation: age and disease, the kind of vessel and narrowing, calcium, the scanner and the image quality, and the quantity that is reported. If something lies outside, three ways are open. One can improve the model, collect new data, or narrow the role of the model [Review of in silico evidence, 2026, Assessing the credibility of in silico evidence].

The texts read here give no numerical limits for “enough”, and complete worked examples are rare. An article from a European project on models of the heart says that medicine still has too few examples of complex models that are worked through from beginning to end [White paper on credibility of cardiovascular models, Landscape]. What regulators ask for in practice, and which trials tested whether patients benefit, is told in hc10 (§§2 and 3) of the series on physics-informed learning.

**To remember.** A validation is a map of the cases in which a model was tested. Outside this map, the published accuracy does not apply, however good it is. Inside it, the accuracy still depends on the mix of cases (§5).

A result that others can repeat

This box lists what has to be published so that others can check a number. When 26 teams calculated the flow in the same five aneurysms, the organisers calculated some results again from the files of the teams. The agreement was mostly very good [Valen-Sendstad et al. 2018, Reported Vs. Computed Quantities]. Of 16 teams that had reported a certain flow, however, 5 differed by more than 10% from the values calculated from their files [Valen-Sendstad et al. 2018, Reported Vs. Computed Quantities]. For one of the five, side branches between the two places can explain it. Of 22 teams that had reported the friction on the wall of the aneurysm, one differed almost 200-fold [Valen-Sendstad et al. 2018, Reported Vs. Computed Quantities]. The authors also warn that the majority of the teams need not be right [Valen-Sendstad et al. 2018, Caveats]. Such a test measures how well calculations agree with each other. The study itself is told in hc6 (§2) of the series on physics-informed learning.

A report should contain:

- the images’ origin, the outlined surface where privacy permits, and the rule for the edge, with the variation between repeated outlines
- every input with its value, its uncertainty, and its origin [Review of in silico evidence, 2026, Reporting]
- the study of the mesh, with the refinement factor and the error left
- the uncertainty of the result [Colebank et al. 2024, Output Uncertainty] and the programs, above all those that draw the published figures [Colebank et al. 2024, Open-Source Software].

**To remember.** Calculate one reported number again from the published files. If this fails, all other checks rest on trust.

### From the image to the decision

This table closes the series. It follows a number from the question to the patient. Each row states what good evidence for the step proves, and what it does not.

| Step                                         | What good evidence proves                                                                               | What stays open                                                                                                  | Where                                              |
|:---------------------------------------------|:--------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------|:---------------------------------------------------|
| Question and role of the model               | which number is needed, and how much harm a wrong one does                                              | whether any model can supply it                                                                                  | Lecture 12 §7                                      |
| Choice of the equations                      | the neglected effects are small for the numbers of this person                                          | whether the inputs are right                                                                                     | Lectures 1, 2, 3, and 4                            |
| Shape from the image                         | the outline can be repeated                                                                             | an error shared by all who use the same rule                                                                     | Lecture 12 §2                                      |
| Conditions at the ends                       | the part of the circulation that was cut off reacts plausibly                                           | its true values in this patient                                                                                  | Lectures 3 and 8, Lecture 5 §1                     |
| Flow and moving wall                         | the flow follows from the shape, the ends, and the wall that were given                                 | whether these belong to the patient                                                                              | Lecture 5                                          |
| Electrical activation                        | an adjusted model comes close to the map to which it was adjusted                                       | whether it predicts a second activation of the same heart                                                        | Lecture 6 §4                                       |
| Muscle                                       | the laws reproduce the experiments to which they were fitted                                            | whether they hold for another kind of test or in another heart, and how strongly the muscle of this person pulls | Lecture 7                                          |
| Growth                                       | for some models and loads, the change agrees with experiments, mostly in its direction                  | the amount, the time that it takes, and the course in the same patient                                           | Lecture 9 §6                                       |
| Program                                      | the equations are solved as intended                                                                    | faults in terms that no test used                                                                                | Lecture 12 §3                                      |
| Mesh, time step, and exchange between models | the result is close to the limit of this program                                                        | whether this limit is right                                                                                      | Lecture 10, Lecture 8 §2, Lecture 12 §4            |
| Parameters of the patient                    | the model reproduces the data used, with a stated interval                                              | errors that the parameters have absorbed                                                                         | Lecture 11                                         |
| Budget of errors                             | which input deserves the next effort                                                                    | what the equations leave out                                                                                     | Lecture 12 §6                                      |
| Prediction against new measurements          | how far the model is off, in this group and for this quantity                                           | other groups, other quantities, and the cause of the error                                                       | Lecture 12 §5                                      |
| Decision                                     | in a trial, whether patients fare better with the model than with the test or care it was compared with | other comparisons, and patients and versions that the trial did not contain                                      | hc10 §3 of the series on physics-informed learning |

From the image to the decision. No row replaces another one.

Two readings of the table are useful. From top to bottom it is a plan for building a model. From bottom to top it is a way to search for a fault: if a prediction fails, the suspects are the rows above it and the measurement with which it was compared.

**To remember.** Evidence does not pass from one row to the next. A solver with a perfect mesh study can work on a wrong outline, and a program with a high accuracy can leave patients no better off. Look for the row without evidence, and begin there.

## 8. Summary

**In short.** A number calculated from an image rests on an outline, an assumed resistance, a program, a mesh, and a comparison with measurements. Each needs evidence of its own kind. In our example a third of a pixel lowers the pressure ratio by about 0.05, as much as separates it from the limit, while the mesh changes it by less than 0.001. How much evidence is enough depends on the harm that a wrong decision does.

- **Words.** Verification compares with mathematics, validation with measurements. Data that were used to set the model are no test of it.
- **Image.** With our solver, a throat of 1.37 in place of 1.50 mm changes the ratio from 0.85 to 0.79. A resistance 20% lower than assumed changes it to 0.80.
- **Program.** A straight tube did not reveal either of the two faults that we had built in. An invented answer in a narrowing tube revealed both.
- **Mesh.** By our calculation, a last change of 1% after doubling the number of elements can leave an error of 2 to 4%. A version of our solver with a missing term settled just as neatly as the correct one.
- **Measurements.** For our artery the known errors alone explain a difference of 0.15 between calculation and wire if the measurement has an SD of 5 mmHg, and of 0.23 if it has 10 mmHg. In our artificial groups, the same model is right in 80% of the vessels of one group and in 64% of the other.
- **Budget.** Under our assumptions the resistance contributes 0.043, the diameter 0.030, the viscosity 0.001, and the mesh 0.0006. If the diameter is known less well than we assume, it can come before the resistance. The error of the equations is missing in this list.
- **Decision.** The question, the role of the model, and the harm of an error come first. Then the evidence is measured against them.

|                                   | Test of the program and the mesh                     | Budget of errors                                   | Validation                                                                        |
|:----------------------------------|:-----------------------------------------------------|:---------------------------------------------------|:----------------------------------------------------------------------------------|
| **What does it calculate?**       | The numerical error of a result                      | The spread of a result that uncertain inputs cause | The difference between prediction and measurement in a group                      |
| **What does it leave out?**       | Whether the equations and the inputs are right       | What the equations neglect, and unknown bias       | The cause of the difference, and other groups                                     |
| **Which data does it need?**      | None from patients                                   | The uncertainty of every input, best measured      | Measurements that did not set the model                                           |
| **When is a simpler one enough?** | If a formula with a known error answers the question | If a single input already spans both decisions     | If the quantity itself can be measured safely, the measurement replaces the model |

The four questions of the series for the three kinds of evidence.

**To remember.** If you can ask only three questions about a calculated number, ask these. How does it change if the outline moves by a third of a pixel? Where does the resistance come from? In which patients was it compared with a measurement?

## 9. Open questions

- **How exact is the diameter from CT in a single coronary artery of a living patient?** One study of 60 patients found a wide scatter in narrow arteries with calcium (box in §2), in patients enrolled from 2009 to 2011. In the papers we hold, we have found no such number for present scanners, or for arteries without calcium. A budget like that of §6 needs it.
- **How much of the spread of the resistance can be predicted?** The spread between people has been measured (hc4 §1). Which part of it remains after an estimate from vessel size and muscle mass is not settled. One study told there still found a wide spread for each gram of muscle (§2).
- **How large is the error of the equations in coronary arteries?** Laboratory models test it with shapes that are known. In patients it is mixed with all other errors. A study that varies one step at a time in the same patients would separate them.
- **When is a sum of evidence enough?** The framework of §7 orders the evidence and does not set numerical limits. How the harm of a wrong decision is translated into an allowed error remains a judgement.
- **How does evidence survive a new version?** Every change of the outline, the program, or the training data can change the result. Which tests have to be repeated is treated in hc10 of the series on physics-informed learning.

## 10. Check yourself

**Explain**

1.  A model is adjusted until it returns the cuff pressure of a patient, and it then does so within 1%. Why is this no validation, and what would be one?
2.  Why does the flow through a narrower throat fall if the resistance behind it is kept, and why does this make the pressure ratio less sensitive to the diameter than a fixed flow would?
3.  Why can the same model have an accuracy of 80% in one study and of 64% in another?

**Estimate**

4.  The outline of our artery is a little too wide: 1.60 in place of 1.50 mm. Use the formula of §2 with $a$ = 1.00 mmHg·s/mL, $b$ = 0.504 mmHg·s²/mL², and $R$ = 23.58 mmHg·s/mL. What is the ratio?
5.  The last refinement made the spacing smaller by a factor of 1.5, and the result changed by 2%. How much error is left for a method of second order, and how much for one of first order?
6.  The resistance of our artery is now known to 10%, and contributes 0.021. The other entries stay as they are. How large is the uncertainty of the ratio, and what comes first now?

**Diagnose**

7.  A group reports: “The solver was verified against Poiseuille flow. The mesh was refined until the pressure loss of the narrowing changed by 0.03%. The solver is therefore correct.” What is missing?
8.  A paper calls its model validated because it agrees with a different program within 2%. What has been shown?
9.  In 200 patients the calculated ratio is lower than the measured one by 0.04 on average. Name four possible causes. Which of them does a finer mesh remove?

**Decide**

10. You have money for one improvement of the example: a mesh with half the spacing, a second rule for the edge with a test on an object of known size, or a measurement of the viscosity. What do you choose?
11. A model was validated in patients who were due for a catheter examination. A clinic wants to use it for people without symptoms. What do you ask for?

**Research**

12. Plan a study that separates the error of the outline from the error of the assumed resistance in the same patients. What do you measure, and what do you compare?

Answers

1.  The cuff pressure was used to set the model, so the agreement only shows that the adjustment worked. A validation compares a quantity that was not used, for example the pressure behind the narrowing measured with a catheter.
2.  The narrower throat adds to the total resistance, and the pressure in the aorta stays the same. Less blood flows, and the loss in the throat, which grows faster than the flow itself, becomes smaller than it would be with the old flow. At 1.1 mm the ratio is 0.64 with a kept resistance, and 0.38 with a kept flow.
3.  The share of right classes depends on how many vessels lie near the limit of 0.80. A small error changes the class there, and hardly ever far away from it. One also compares with the better of the two rules that always give the same answer.
4.  $24.58\,Q + 0.504\,Q^2 = 100$ gives $Q$ = 3.78 mL/s, and 23.58 × 3.78 ÷ 100 = 0.89. With the solver it is 0.88. An error of 0.1 mm upwards raises the ratio by less than the same error downwards lowers it.
5.  Second order: 2% ÷ (1.5² − 1) = 1.6%. First order: 2% ÷ (1.5 − 1) = 4%.
6.  √(0.021² + 0.030² + 0.001²) = 0.037. The diameter is now the largest entry.
7.  A test that uses the terms for the change of the radius, for example an invented answer in a narrowing tube. The straight tube cannot see faults in these terms, and the small change of the mesh only shows that the program is close to its own limit. In our example a program with a missing term had an error band of 0.03%, like the correct one, and a pressure loss of 2.9 in place of 15.0 mmHg. Even with this test, only the program would be verified, and not the model of the artery.
8.  The two programs agree. If they solve the same equations, this supports the verification of both. If one is simpler, it supports the simplification. No measurement was involved, so nothing has been shown about the vessel.
9.  An outline that is too narrow, a resistance that is assumed too low, equations that lose too much pressure, or a wire that reads too high. A finer mesh removes none of them. It would remove only a numerical error, which has to be estimated separately.
10. The second rule with the test object. In the budget, the diameter stands far above the viscosity and the mesh, and a bias of the rule is not removed by repetition. With the errors assumed in §6, a better estimate of the resistance would help even more, but it is not on offer.
11. For a validation in people without symptoms, or for a narrower role of the model. In such a group fewer narrowings are significant and the ratios are distributed differently. The accuracy, and even more the meaning of a positive result, will change. One also asks what harm a false alarm does in healthy people.
12. In the same patients one needs the pressure ratio by wire, the flow or the resistance measured at the same time, and a second image of the channel with a finer method. Then the model is run four times: with both estimated inputs, with the measured shape only, with the measured resistance only, and with both measured. The change from each replacement shows the effect of that input. The gains need not add up, because two errors can cancel. In our artery, a throat 0.1 mm too narrow and a resistance 20% too high together give the right ratio of 0.85, and correcting the outline alone gives 0.88. What remains with both measured contains the equations, the program, and the measurements. If the resistance was calculated from the pressure of the wire, this reading stands on both sides of the comparison. One therefore also compares the pressure loss at the measured flow, which needs no resistance. The analysis and the role of the model are fixed before the data are seen, and vessels of the same patient are not counted as independent.

## 11. Limits of the evidence

**In short.** The example is made up, and its ranking of the errors is not a result about patients. The measured errors of CT come from one study of difficult cases and from two abstracts, and the standard for models of medical devices only through a review. The published comparison that we read closely was carried out by the maker of the program.

- **One artery.** The numbers of §§2, 4, and 6 belong to one round, straight, rigid vessel with steady flow. With a speed of 0.5 in place of 0.6 m/s in the open vessel, its ratio would be 0.88, and the margin for the diameter 0.22 in place of 0.12 mm.
- **Assumed uncertainties.** The 20% for the resistance and the 10% for the viscosity are assumptions. The 0.08 mm for the diameter follow our artificial image, and the study of 60 patients suggests more (box in §2). The 29% for the resistance come from a measurement between people.
- **An image without noise.** Calcium, motion, noise, and side branches are missing in Figure 1, and all of them can enlarge the error.
- **Artificial groups.** The accuracies of 80 and 64% are ours. They show the effect of the group, and not the accuracy of any program.
- **Interests.** The study in §5 comes from the maker of the program and is told by the regulator. The two earlier studies, with 252 and 103 patients, come from the same maker. The method in the laboratory box is tested by its own authors.
- **At second hand.** The definitions and the framework of §7 come from a review of the standard, and the shares of the earlier study in §5, the rejected scans in §5, and the difference to the wire in §7 from another review. The scatter of 5 mmHg and the 20% for the wire in §5 are also told by papers that cite the work of others.
- **Not covered by the series.** No lecture explains how the unloaded shape of a vessel or a heart is found from an image, how models of turbulence work, how the atria are modelled, or how single organs control their own flow. A study can depend on each of them.
- **Only abstracts.** Two of the three comparisons of CT with ultrasound were read as abstracts.

**To remember.** Take the order of the steps and the ways of testing from this lecture. Measure the numbers again for your own vessel, image, and program.

Table of evidence

| Result                                                             | Source                                          | Kind of evidence                                                            | Cases and check                                                    |
|:-------------------------------------------------------------------|:------------------------------------------------|:----------------------------------------------------------------------------|:-------------------------------------------------------------------|
| Third of a pixel, budget, faults in the program, artificial groups | ours                                            | calculation                                                                 | solver against known answers and against the full steady equations |
| Channel in narrow arteries with calcium, CT against ultrasound     | Noll et al. 2013                                | measurement in patients                                                     | 60 patients, 252 cross-sections                                    |
| Channel area, CT against ultrasound                                | Fischer et al. 2013, abstract                   | summary of studies in patients                                              | 42 studies, 1,360 patients                                         |
| Share of plaque, CT against ultrasound                             | Stolzmann et al. 2012, abstract                 | measurement outside the body                                                | 9 arteries, 284 cross-sections                                     |
| Repeated outlines of lung arteries                                 | study of lung vessels from images (PMC10836077) | one image, model in one dimension                                           | 1 volunteer, no measured pressure                                  |
| Pressure ratio from CT against wire                                | US regulator, review DEN130045                  | prospective study by the maker, several centres                             | 254 patients, 484 vessels                                          |
| Earlier study, 90 and 54%                                          | Zhu et al. 2026, a review                       | study by the maker, told by a review                                        | 252 patients                                                       |
| Difference to the wire, −0.022 ± 0.116                             | Zhu et al. 2026, a review                       | study by the maker with an earlier version of the program, told by a review | 103 patients, 159 vessels                                          |
| Silicone network                                                   | Alastruey et al. 2011                           | model against a laboratory experiment, no fitting                           | 70 places in one network                                           |
| Narrowed tube with water                                           | Gamilov et al. 2026                             | model against a laboratory experiment                                       | 1 shape                                                            |
| Flow in five aneurysms                                             | Valen-Sendstad et al. 2018                      | comparison of calculations                                                  | 26 teams                                                           |

**To remember.** Only three rows compare a calculated pressure with a measurement in patients. They concern classes or differences in selected groups.

## Further reading

- Roache (1997): a short and clear review of numerical errors and of the difference between verification and validation (Roache 1997).
- Review of evidence from computer models in medicine: definitions, risk, and applicability with examples (Review of in silico evidence, 2026).
- Colebank et al. (2024): a guideline for cardiovascular models, with calibration, uncertainty, and reporting (Colebank et al. 2024).
- Zhu et al. (2026): a review of the pressure ratio from CT, with its studies and their weak points (Zhu et al. 2026).
- US regulator, DEN130045: a public review of one program, good material for the eight questions of §5 (US regulator, review DEN130045).
- Series on physics-informed learning: hc4 for the pressure ratio and its resistance, hc5 (§2) for a narrowed aorta, hc6 (§2) for the teams that calculated the same aneurysms, and hc10 for regulation and trials.
- Background modules M2 §1 and §11 for orders and mesh studies, M8 §2 for agreement, M8 §3 for classes, and M8 §6 and §9 for uncertainty.

## References

- 1D vascular networks from segmented images. Computational framework for the generation of one-dimensional vascular models accounting for uncertainty in networks extracted from medical images. https://pmc.ncbi.nlm.nih.gov/articles/PMC10836077/
- Alastruey et al. 2011. Pulse wave propagation in a model human arterial network: Assessment of 1-D visco-elastic simulations against in vitro measurements. https://doi.org/10.1016/j.jbiomech.2011.05.041
- Buoso et al. 2019. Reduced-order modeling of blood flow for noninvasive functional evaluation of coronary artery disease. https://interfacegroup.ch/content/uploads/2025/01/2019_Buoso_BMMB.pdf
- Colebank et al. 2024. Guidelines for mechanistic modeling and analysis in cardiovascular research. https://cheslerlab.org/wp-content/uploads/2024/10/colebank-et-al-2024-guidelines-for-mechanistic-modeling-and-analysis-in-cardiovascular-research.pdf
- Figueroa et al. 2006. A coupled momentum method for modeling blood flow in three-dimensional deformable arteries. https://bloodflow.engin.umich.edu/wp-content/uploads/sites/165/2014/07/CMM-CMAME-2006.pdf
- Fischer et al. 2013 (abstract). ebi.ac.uk/europepmc/webservices/rest/article/MED/24148779?resultType=core&format=json. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/24148779?resultType=core&format=json
- Gamilov et al. 2026. Physics-informed neural network for evaluating pressure drop in arterial stenoses based on simulation data. https://crm-en.ics.org.ru/uploads/crmissues/crm_2026_3/14_gamilov_en.pdf
- Noll et al. 2013. Lumen and calcium characteristics within calcified coronary lesions. Comparison of computed tomography coronary angiography versus intravascular ultrasound. https://pmc.ncbi.nlm.nih.gov/articles/PMC3915947/
- Nolte and Bertoglio 2022. Inverse problems in blood flow modeling: A review. https://pmc.ncbi.nlm.nih.gov/articles/PMC9541505/
- Review of in silico evidence, 2026. Ensuring the quality of in silico evidence: application to medical devices. https://academic.oup.com/bib/article/27/4/bbag442/8762911
- Roache 1997. Quantification of uncertainty in computational fluid dynamics. http://ftp.demec.ufpr.br/CFD/bibliografia/erros_numericos/Roache_1997.pdf
- Stolzmann et al. 2012 (abstract). ebi.ac.uk/europepmc/webservices/rest/article/MED/22622346?resultType=core&format=json. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/22622346?resultType=core&format=json
- Textbook on modelling the cardiovascular system (preview). Mathematical Modelling of the Human Cardiovascular System (preview). https://api.pageplace.de/preview/DT0400.9781108572293_A37530340/preview-9781108572293_A37530340.pdf
- US regulator, review DEN130045. DE NOVO CLASSIFICATION REQUEST FOR FFRCT V. 1.4. https://www.accessdata.fda.gov/cdrh_docs/reviews/den130045.Pdf
- Valen-Sendstad et al. 2018. Real-World Variability in the Prediction of Intracranial Aneurysm Wall Shear Stress: The 2015 International Aneurysm CFD Challenge. https://pmc.ncbi.nlm.nih.gov/articles/PMC6290689/
- White paper on credibility of cardiovascular models. Building credibility of computational models in cardiovascular medicine through verification and validation. https://www.europeandissemination.eu/wp-content/uploads/2024/03/SIMCARDIO-compressed.pdf
- Zhu et al. 2026. Imaging-Derived Coronary Fractional Flow Reserve: Advances in Physics-Based, Machine Learning, and Physics-Informed Methods. https://pmc.ncbi.nlm.nih.gov/articles/PMC12935008/
