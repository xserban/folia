# Coronary arteries: the pressure ratio from CT

Source: https://xserban.github.io/folia/pinn-cardio/posts/hc4-coronary/ · Version 0.13 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Zhu et al. 2026a, Section 2.1 Fractional Flow Reserve (FFR)], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what a pressure ratio calculated from a CT scan of the coronary arteries rests on. It follows a made-up patient with a ratio of 0.86, calculates how the small vessels behind the narrowing change it, and asks what networks add and whether patients fared better in trials. It helps to have read Lecture 1, which introduces the pressure ratio and the levels of evidence. Other medical knowledge is not needed. Nothing in the lecture is medical advice.*

## Introduction

If a coronary artery is narrowed, the pressure ratio describes what the narrowing does to the flow. It is the pressure behind the narrowing divided by the pressure in the aorta, at the largest flow that the vessel can carry. Measured with a wire in the artery it is called the fractional flow reserve (FFR), and a value of 0.80 or less [Zhu et al. 2026a, Section 2.1 Fractional Flow Reserve (FFR)] is generally taken as a sign that the narrowing limits the flow. Programs can also calculate it from a CT scan of the coronary arteries, without a catheter. Lecture 1 used such a calculated ratio to show how a single number is judged.

This lecture stays with the ratio and asks three further questions. Which information does a program need that the CT scan does not contain? What does a neural network add if it was trained on the results of such a program? And did patients fare better when their doctors used the ratio?

Two kinds of ratio have to be kept apart. A **computed ratio** comes from a solver, a program that solves equations of the flow. A **learned ratio** comes from a network that was trained on examples. Published papers often use the same abbreviation for both, so the text says each time which one was used. A narrowing is called *significant* if the wire shows 0.80 or less.

**Running example.** The patient of Lecture 1 had a narrowing of 50% of the diameter in one coronary artery and a computed ratio of 0.78. A second patient has chest pain on exertion as well, and the CT scan shows a narrowing of the same shape, again 50% of the diameter. Here the program returns 0.86. The decision is the same as before: should the patient be referred for a catheter examination? **Both patients are made up,** and nothing in this lecture is advice for the treatment of a real patient.

| Line              | For the second patient                                                                     |
|:------------------|:-------------------------------------------------------------------------------------------|
| **Decision**      | Refer for a catheter examination, or not                                                   |
| **Measured**      | The shape of the coronary arteries, on the CT scan                                         |
| **Assumed**       | The resistance of the small vessels behind the narrowing, and with it the maximal flow     |
| **Computed**      | The pressure ratio behind the narrowing, 0.86, by a solver or by a network that copies one |
| **Compared with** | The pressure wire, in other patients                                                       |

The two patients have the same narrowing and different ratios. This is no mistake of the program. It assigned different flows to the two arteries, for example because one of them supplies a larger part of the heart muscle.

**Outline.** §1 contains the main calculation. It shows how strongly the ratio depends on the resistance of the small vessels, which the image does not show. §2 asks what a network learns from a solver, and §3 how well learned ratios agree with the wire. §4 presents the randomised trials in which a ratio guided the treatment, first the ratio from CT and then the ratio from X-ray images. §5 returns to the resistance and asks what equations can add in the training of a network. §6 treats a second quantity in the same arteries, the friction of the blood on the wall. The levels of evidence are defined in Lecture 1 §4, and official clearances belong to Lecture 10 §2.

**To remember.** Do not translate a percentage of narrowing into a pressure ratio. Ask for the ratio itself, and then for the flow or the resistance that was assumed to obtain it.

## 1. The resistance behind the narrowing

**In short.** The pressure ratio depends on the narrowing and on the small vessels behind it. In a simple model of the second patient, the ratio falls from 0.86 to just below 0.80 if the small vessels resist the flow 26% less than assumed. The narrowing looks the same in both cases. In 108 patients in whom the resistance was measured, about one in six lay that far below the middle value, by our estimate. This is not the error of a program, and one study found no higher ratio where the resistance was much higher. A channel traced 0.17 mm too narrow has a similar effect on the computed value.

Lecture 1 §3 changed the assumed flow and followed the effect on the ratio. The flow, however, is not set by hand in the body. It results from the pressure in the aorta and from everything that resists the blood on its way. The calculation is repeated here one step earlier, with the resistance.

### Two losses in series

On its way from the aorta to the veins, the blood loses its pressure in two places. The first is the narrowing, which is visible on the scan. The second is the network of small vessels in the heart muscle, which is too fine for it. The same flow passes both, one after the other.

The loss in the small vessels is the flow multiplied by their resistance $R$. The loss in the narrowing has two parts, friction on the wall and eddies behind the narrowest point. Friction grows in proportion to the flow $Q$, and the loss in the eddies grows with its square. If $p_a$ is the pressure in the aorta and the small remaining pressure in the veins is neglected, the parts add up to

$$
p_a = \underbrace{a\,Q + b\,Q^2}_{\text{narrowing}} + \underbrace{R\,Q}_{\text{small vessels}}.
$$

The pressure behind the narrowing is what remains for the small vessels, so the pressure ratio is $R\,Q/p_a$. The numbers $a$ and $b$ describe the shape of the narrowing. They can be calculated from the image. The number $R$ cannot.

**To remember.** Read the pressure ratio as a division of the pressure between two resistances. A value near 1 can mean a harmless narrowing, or small vessels that let little blood pass.

### The ratio for another resistance

The second patient has an artery of 3 mm that narrows smoothly to 1.5 mm. For this shape, $a = 1.15$ mmHg·s/mL and $b = 0.72$ mmHg·s²/mL². The pressure in the aorta is 100 mmHg. The solver has assumed that the artery would carry 4.24 mL/s at its maximal flow if it were open, which corresponds to a mean velocity of 0.6 m/s. The resistance of the small vessels is then 100 ÷ 4.24 = 23.6 mmHg·s/mL.

With the narrowing, a flow of 3.66 mL/s satisfies the equation. The narrowing takes away 14 mmHg, 4 by friction and 10 in the eddies, and 86 mmHg remain. The ratio is 0.86.

> **Calculation.** The ratio for the assumed resistance: Friction: 1.15 × 3.66 = 4.2 mmHg; Eddies: 0.72 × 3.66² = 9.6 mmHg; Small vessels: 23.58 × 3.657 = 86.2 mmHg; Together: 100 mmHg, the pressure in the aorta; Ratio: 86.2 ÷ 100 = 0.86

Now let the true resistance of the small vessels be 26% lower, 17.5 mmHg·s/mL. More blood flows, 4.57 mL/s, and the narrowing takes away 20 mmHg. The true ratio is just below 0.80.

> **Calculation.** The ratio for a resistance 26% lower: Resistance: 0.74 × 23.6 = 17.5 mmHg·s/mL; Flow for which the three pressures add up to 100 mmHg: 4.57 mL/s; Loss: 1.15 × 4.57 + 0.72 × 4.57² = 20.3 mmHg; Ratio: 1 − 0.203 = 0.80

The program has seen nothing of this. It would show 0.86, and the patient would not be referred. The wire would show a value at the limit. The 26% was chosen by us so that the limit is reached. The last part of this section compares it with measurements.

Two limits belong to this result. First, it holds for a ratio near 0.80. By the same formula, a narrowing of 40% of the diameter has a ratio of 0.93, and the resistance would have to be 55% lower to reach the limit. A narrowing of 60% has a ratio of 0.73, and a resistance 30% higher would bring it to 0.80. Second, the resistance is not the most sensitive quantity. Per cent for per cent, an error of the smallest diameter changes the ratio about two and a half times as much. The resistance matters because it can be wrong by many per cent, and because the image does not show it.

> **Calculation.** The same calculation for two other narrowings: 40% of the diameter: ratio 0.93, and 0.80 is reached with a resistance 55% lower; 60% of the diameter: ratio 0.73, and 0.80 is reached with a resistance 30% higher

> **Calculation.** One per cent of each quantity: Diameter 1.485 mm instead of 1.50 mm: the ratio falls by 0.0048; Resistance 1% lower: the ratio falls by 0.0019; 0.0048 ÷ 0.0019 = 2.5

This is the mechanism of Lecture 1 §3, seen from its cause. The lower resistance raises the flow by a quarter , and a larger flow loses more pressure in the same narrowing. In Lecture 1 the change went the other way. The true flow was smaller, and a computed 0.78 became a true value above 0.80. The two directions lead to opposite errors:

> **Calculation.** The change of the flow: 4.57 ÷ 3.66 = 1.25

| Small vessels, compared with the assumption | True flow | True ratio | Error of a computed value near 0.80   |
|:--------------------------------------------|:----------|:-----------|:--------------------------------------|
| lower resistance                            | larger    | lower      | a significant narrowing can be missed |
| higher resistance                           | smaller   | higher     | a false alarm can result              |

The second row can apply when the small vessels are themselves diseased. A clinical review states that the ratio measured with the wire is influenced by the resistance of the small vessels [Sparasci et al. 2026, 3.1. Functional Assessment of Epicardial CAD], and that contradictions between it and pressure indices measured at rest are more frequent when the small vessels are diseased [Sparasci et al. 2026, 3.1. Functional Assessment of Epicardial CAD]. A higher ratio is then no computing error of the wire. The wire measures what the narrowing does at the flow that this patient can reach. A program that assumes healthy small vessels answers a different question.

The first patient fits into the same picture. With the same narrowing, the model gives 0.78 if the resistance is 31% lower than in the second patient. The same narrowing therefore fits 0.86 and 0.78, depending on how much muscle the artery supplies.

> **Calculation.** A ratio of 0.78 with the same narrowing: Resistance: 0.69 × 23.6 = 16.3 mmHg·s/mL; Flow: 4.80 mL/s; Loss: 1.15 × 4.80 + 0.72 × 4.80² = 22 mmHg

**Figure 1.** The computed ratio stays where it is while the true one moves with the resistance of the small vessels. The curve shows the true ratio of the second patient for different resistances, the dashed line the value that the program computes with its assumption, and the thin line the limit of 0.80. *Try:* move the resistance until the true ratio falls below 0.80. Then set it to “as assumed” and let the program trace the channel too narrow. *Simplified:* one vessel, a steady flow, a formula instead of a solver, and no pressure in the veins.

Figure 1 also shows where the assumption matters little. If the resistance is higher than assumed, both values stay above the limit, and the decision is the same.

Where 1.15 and 0.72 come from

**Friction.** For a steady flow in a straight tube of diameter $D$, the loss over a length $L$ is $128\,\mu L\,Q/(\pi D^4)$, with the viscosity $\mu$ of the blood. This is the law of Poiseuille. We apply it to every thin slice of the narrowing, which is 12 mm long, and add the slices. This gives 0.88 mmHg·s/mL. The 20 mm of open vessel behind the narrowing add 0.26, and the sum is 1.15 after rounding. A viscosity of 3.5 mPa·s was used.

**Eddies.** The blood leaves the narrowest point as a fast jet. When the jet mixes with the slower blood behind it, a pressure of $\tfrac{1}{2}\rho\,(U_t - U)^2$ is lost, where $U_t$ is the mean velocity at the narrowest point, $U$ the one in the open vessel, and $\rho$ = 1060 kg/m³ the density. Expressed with the flow, this is $b\,Q^2$ with $b$ = 0.72 mmHg·s²/mL².

**Check against a solver.** The two formulas are approximations. For the same shape and nearly the same conditions, the solver of cm10 §2 in the series on computational cardiovascular modelling finds 0.85 instead of 0.86. The margin to the limit is then smaller. According to cm10, a resistance 20% lower, or a narrowest point of 1.38 mm, is enough to reach 0.80.

**To remember.** Check a simple formula against a solver once for the shape in question. It then shows which assumption matters. The exact point at which the class changes should come from the solver.

### The traced channel

The shape itself is measured, but not without error. The loss in the narrowing depends strongly on the smallest diameter. If the program traces the channel at 1.33 mm instead of 1.50 mm, it computes just under 0.80 instead of 0.86, although the assumed resistance is right. The difference of 0.17 mm is small compared with the images. In one study, the reconstructed slices of the scan were 0.75 mm thick [Eberhard et al. 2020, CT data acquisition]. The edge of a vessel can be located more finely than one slice, because the brightness changes gradually across it. How finely depends on the image and on calcium in the wall (§3).

Two unknowns thus act on the same number, and the number does not reveal which of them is wrong. Drugs add a third point. When the scan is made, nitrates are given to widen the arteries, as in the catheter examination, and the document on the first program admitted in the United States warns that the results may suffer without them [FDA De Novo DEN130045 (FFRCT v1.4), LIMITATIONS].

**To remember.** Near 0.80, repeat the calculation with another resistance and with a channel traced slightly narrower and wider. If the class changes within the plausible range, the scan does not settle the decision, however exact the solver is. Fix the range beforehand and from measurements, because a very small range confirms nearly every value and a very large one none.

### How programs choose the resistance

A solver cannot start without a value for the small vessels. A review of 2026 calls the conditions at the ends of the arteries often the most influential and most uncertain part [Zhu et al. 2026a, Section 2.2.1 3D Navier-Stokes Equations] of such models. In common practice the total flow is derived from the mass of the heart muscle or the size of the vessels. One learned program takes the muscle mass from the same CT images [Nous et al. 2020 (CRESCENT), CT-FFR analysis]. The flow is then divided among the branches, frequently by Murray’s law, which derives the shares from the diameters. This rule is an assumption about healthy vessels and no law of physics (see pn4 §4 in the series on physics-informed networks).

Such rules give every patient the average of a group with the same muscle mass. They can be right on average and still miss the individual patient whose small vessels differ. The review notes that the resistance of the branches and the effect of the drug are rarely observed directly [Zhu et al. 2026a, Section 3.1.1 Full-order CFD] in routine work.

**To remember.** Ask the maker of a program how the resistance is set and what happens in patients with diseased small vessels. A value that comes from the muscle mass describes a group, not the patient.

### How widely the resistance differs between patients

The resistance can be measured during a catheter examination. Gallinoro et al. let salt solution at room temperature flow into the artery and calculated the blood flow from the temperature of the mixture (Gallinoro et al. 2021). They divided the pressure behind the large artery by this flow [Gallinoro et al. 2021, Microcirculation Assessment With Intracoronary Continuous Thermodilution], which is the $R$ of our calculation. The 108 patients [Gallinoro et al. 2021, Baseline and Clinical Characteristics] of one hospital had suspected angina and no narrowing above 50% [Gallinoro et al. 2021, Patients Included] in the artery that was examined, the one on the front of the heart. At maximal flow, the median resistance was 371 Wood units, and the middle half of the patients lay between 302 and 444 [Gallinoro et al. 2021, Hemodynamics]. In the units of this lecture the median is 22.3 mmHg·s/mL, close to the 23.6 of the second patient.

> **Calculation.** The measured resistances in the units of this lecture: One Wood unit is 1 mmHg·min/L = 0.06 mmHg·s/mL; Median: 371 × 0.06 = 22.3 mmHg·s/mL; Lower end of the middle half: 302 × 0.06 = 18.1 mmHg·s/mL, 19% below the median; Upper end: 444.3 × 0.06 = 26.7 mmHg·s/mL, 20% above it

One patient in four thus had a resistance at least 19% below the median. For a deviation of 26% or more we estimate about one patient in six. The deviation in the main calculation is therefore neither extreme nor typical.

> **Calculation.** Share of patients at least 26% below the median, estimated from the middle half: Limit: 0.74 × 371 = 275 Wood units; If the values follow a bell curve, its standard deviation is (444 − 302) ÷ 1.35 = 105; (371 − 275) ÷ 105 = 0.91 standard deviations below the median, and 18% of the curve lie beyond; If the logarithms follow a bell curve, the share is 15%

This is not yet the frequency with which a program errs by 26%. A program may set the resistance according to the size of the heart muscle, and a part of the spread comes from this size. What remains can be smaller. A further part is error of the measurement, which the paper does not separate. The patients also had milder narrowings than ours, and only one of the coronary arteries was examined.

A second study suggests that the spread does not disappear when the muscle is taken into account. Du et al. related the resistance to each gram of muscle in 654 patients, with the pressure from the wire and the flow from a nuclear scan (Du et al. 2026). The mean was 36.5, with a standard deviation of 18.3 [Du et al. 2026, t1] mmHg·min·g/mL, half of the mean. The unit differs from the one above because the flow is given for each gram of muscle. This value contains the errors of two examinations that were made up to 30 days apart [Du et al. 2026, ¶6], so the true spread is probably smaller.

How much accuracy a wrong resistance costs is not settled, and the study of Du et al. speaks against a large effect. The patients whose small vessels reacted poorly had a much higher resistance than the others, 47.8 against 29.8 [Du et al. 2026, t1]. Their narrowings were equally severe on average. By the calculation above, their pressure ratio should be higher. It was 0.81 against 0.82 [Du et al. 2026, t1]. The authors conclude that the reserve of the small vessels does not depend on the narrowing. The rise of the ratio that our calculation predicts did not show. This is a warning, although pressure and flow were not measured at the same time [Du et al. 2026, ¶57].

Two further results on the weight of the resistance

Two results that we know only through other papers also suggest that the resistance may matter less than the calculation implies. Neither settles the question.

- A review reports that in patients with diabetes, whose small vessels are at higher risk, the accuracy of a learned ratio did not change [Bednarek et al. 2025, ‘Overview of AI solutions’]. This is weaker evidence than it seems. In the measurements of Gallinoro et al., the resistance at maximal flow did not differ clearly between patients with and without diabetes [Gallinoro et al. 2021, Hemodynamics] either, although only 21 had diabetes.
- In a study cited by Li et al., the smallest diameter had a larger effect on the ratio than the resistance [Li et al. 2024, Discussion]. This agrees with the comparison per cent for per cent above.

**To remember.** If a group with diseased small vessels shows no loss of accuracy, ask whether its resistance at maximal flow was different at all.

**To remember.** The resistance at maximal flow differs widely between patients. How much of this a program captures is known only if its assumed values are compared with measured ones. Ask for this comparison before you blame the small vessels for an error, or rule them out.

## 2. A network trained on a solver

**In short.** A network trained on computed ratios returns the solver’s answer in seconds, with the solver’s assumptions. In the second patient, its copying error is about fifteen times smaller than the effect of a resistance 26% below the assumption. Close agreement with the solver alone therefore says nothing about the wire. The solver itself must have been compared with it. Two commercial learned programs gave clearly different answers on the same scans.

A solver has to be run anew for every patient. A network can be trained beforehand on many solved cases and then only has to be evaluated. For a coronary artery this saves minutes of computing (see Lecture 1 §6, which places them beside the reader’s work). What does the network know about the patient afterwards?

### What the network has learned

The best-known example is the network of Itu et al., which Lecture 1 §1 introduces (Itu et al. 2016 (abstract)). It was trained on artificial coronary trees whose ratios a solver had computed [Itu et al. 2016 (abstract), ¶4]. A later paper gives the details: 12,000 artificial trees [Eberhard et al. 2020, FFR\<sub\>CT\</sub\>] and 28 numbers that describe the tree [Eberhard et al. 2020, FFR\<sub\>CT\</sub\>] as input.

Three things follow from this construction:

- **The network has never seen a measured pressure.** Whatever the solver does wrong in a systematic way, the network learns as if it were right.
- **The assumed resistance is part of what was learned.** It was fixed by a rule when the examples were computed. A patient who breaks the rule receives the answer for a patient who follows it.
- **The shape comes from the scan, as before.** The channel still has to be traced, and an error in the tracing enters the network in the same way as the solver.

For the second patient, the copy returns 0.86, as its solver does. The copying error of the network of 2016 had a standard deviation of 0.004 [Itu et al. 2016 (abstract), ¶4] in 87 patients. It is as large as the effect of a resistance about 2% below the assumption. The effect of a resistance 26% below it is 0.06, about fifteen times as large.

> **Calculation.** Copying error beside the effect of the resistance: Effect of the resistance: 0.86 − 0.80 = 0.06; Standard deviation of the copying error: 0.0039; 0.06 ÷ 0.0039 = 15

**To remember.** Before you train a better copy, compare its error with the uncertainty of the inputs. If the copying error is much smaller, further training does not help the patient.

### Agreement with the solver and with the wire

Two comparisons are possible, and they answer different questions. In the same 125 narrowings, the network of 2016 had a correlation of 0.9994 with its solver and of 0.73 with the wire [Itu et al. 2016 (abstract), ¶4]. The registry MACHINE, a collection of examined cases from five centres, repeated both comparisons on 525 vessels. The learned and the computed ratio had a correlation of 0.997 [Coenen et al. 2018 (abstract), ¶4] with each other. Against the wire both reached the same area under the curve, 0.84 [Coenen et al. 2018 (abstract), ¶4]. This area is 0.5 for guessing and 1 for a perfect separation of significant and other narrowings. We know both studies only from their abstracts.

The copy is thus as good as its original, and no better. Under two conditions this has to be so on average. If the copying error is zero on average and has nothing to do with the error of the solver, the copy cannot come closer to the wire than the solver does, measured by the mean squared difference. Correlations and classes can deviate a little by chance. Lecture 1 §4 states the rule, and Lecture 10 §1 calculates an example.

**To remember.** Report the comparison with the solver as a check of the training, and the comparison with the wire as the result. If only the first is available, the accuracy in patients is unknown, unless the solver itself was compared with the wire in similar patients.

### Two learned programs on the same scans

If every learned program copied the same solver with the same assumptions, all of them would give the same answer. Li et al. applied two commercial programs to the scans of 72 patients in one hospital (Li et al. 2024). The paper describes both as based on artificial intelligence. The mean ratios were similar, 0.867 and 0.886 [Li et al. 2024, Paired sample t-test], but the agreement in single vessels was only moderate, with an intraclass correlation of 0.58, 95% interval 0.45 to 0.68 [Li et al. 2024, ICC]. On this scale 1 means identical values. The first program placed 35 of the 216 vessels [Li et al. 2024, Bland-Altman consistency analysis] in the significant range, the second 47.

The wire was used in too few patients to say which program was closer to the truth. The difference between the programs was related to the quality of the images, and to a displacement of the vessel within them [Li et al. 2024, Influence factor], which points to the traced channel. The study does not separate the causes within the programs. They may trace the channel differently, assume different resistances, or have been trained on different examples. The authors note that one of the two had no approval from the Chinese authority [Li et al. 2024, Discussion]. For the reader the practical point remains that “a learned ratio from CT” is not one method.

**To remember.** An accuracy belongs to a named program in a named version. Do not transfer it to another program because both are trained networks and use the same abbreviation.

## 3. Learned ratios against the wire

**In short.** In the largest registry that we hold, a learned ratio placed about four of five vessels on the right side of 0.80. The visual assessment of the same scans was right in about three of five, no more than the fixed answer “not significant” would reach. Heavy calcium in the arteries lowers the accuracy, and values near the limit are the least certain. A network trained directly on the wire, without a flow model, reached a similar accuracy only when radiologists checked its input.

Agreement with the wire is the question that matters to the patient, and for the learned ratio it has been examined in many groups. The results resemble each other on average. They differ according to who was examined and how well the arteries could be seen.

### The registry and the other studies

In the registry of Coenen et al. the learned ratio was right in 78% of the vessels, against 58% for the visual assessment of the CT scan [Coenen et al. 2018 (abstract), ¶4]. Counted by patient, it was 85% against 71% [Coenen et al. 2018 (abstract), ¶4]. The gain came largely from false alarms. Of 85 patients with a false alarm in the visual assessment, 62 were classified correctly [Coenen et al. 2018 (abstract), ¶4]. The abstract does not say how many patients were changed from a right class into a wrong one. If the gain came only from corrected false alarms, the shares lead to about 13. If the learned ratio also found patients whom the visual assessment had missed, there were more.

> **Calculation.** Patients whose class was changed for the worse: More patients right: (85% − 71%) × 351 = 49; Corrected: 62; Changed for the worse: 62 − 49 = 13, or between about 10 and 16 with the rounding of the shares

A share of right answers has a meaning only beside a simple rule. In this registry, 60% of the vessels were not significant according to the counts in a later table [Lian and Zhang 2025, Studies and selection]. Someone who always answered “not significant” would be right in 60%. The learned ratio is clearly better than this rule, and it is still wrong in about one vessel of five.

> **Calculation.** Right and wrong classes in the registry: Significant narrowings: 171 found, 41 missed; Other narrowings: 239 right, 74 false alarms; Right: 410 of 525 = 78%, wrong: 115 of 525 = 22%; The rule “never significant”: 313 of 525 = 60%

The visual assessment, with 58%, was no better than the rule by this share. The gain of 20 percentage points was thus made over a weak rival that uses the same scan. The areas under the curve, 0.84 against 0.69 [Coenen et al. 2018 (abstract), ¶4], are the fairer comparison, because they do not depend on the limit chosen for the visual assessment. The same check belongs beside the network of 2016. It was right in 83% of the 125 narrowings [Itu et al. 2016 (abstract), ¶4], and “never significant” would have been right in 70% without any method.

> **Calculation.** The rule “never significant” in the group of 2016: Narrowings above 0.80 on the wire: 125 − 38 = 87; 87 ÷ 125 = 70%

The rule itself has a limit. It finds no significant narrowing at all, and it is right more frequently the rarer these are. If the learned ratio recognised the same shares as in the registry, the rule would be right more frequently as soon as fewer than about 23% of the vessels were significant, and it would still be useless.

The table with these counts belongs to a meta-analysis, a joint evaluation of 13 studies on learned ratios. On average they recognised 84% of the significant narrowings and 83% of the others [Lian and Zhang 2025, Meta-analysis]. The studies differed much more than chance would explain [Lian and Zhang 2025, Discussion]. The five largest, with 200 or more cases, found only 79 and 81% [Lian and Zhang 2025, Discussion], and the authors regard these as closer to the truth. One of these five, with 557 vessels, had 63 and 68% [Lian and Zhang 2025, Studies and selection]. Studies that were planned in advance gave a lower area under the curve than those that looked back at old cases, 0.85 against 0.90 [Lian and Zhang 2025, Meta-analysis], but there were only three of them.

Is the learned ratio more accurate than the computed one? A review reports another meta-analysis in which the learned ratio was equally sensitive, and better in specificity and accuracy [Bednarek et al. 2025, ‘Overview of AI solutions’]. We do not hold that analysis. If its studies tested one kind of ratio each, the two were measured in different patients, and the difference can come from the patients. The registry applied both to the same vessels and found no difference. For this question, a comparison within the same vessels is the stronger one.

Near the limit, the accuracy falls. The same review cites a report in which one learned program was right in only 62% of the narrowings between 0.70 and 0.79 [Bednarek et al. 2025, ‘Overview of AI solutions’]. The passage gives no number of narrowings, and it does not say whether the range refers to the wire or to the program. A lower accuracy near the limit agrees with the calculation of §1, but it does not show that the resistance is the cause. An error of any origin changes the class of a narrowing at 0.79 more easily than of one at 0.60.

**To remember.** Compare a share of right answers with the share that the simplest fixed answer would reach in the same group, and ask separately how many significant narrowings were missed. Then ask for the results between about 0.70 and 0.90, because the decisions in question are made there.

### Calcium and image quality

Deposits of calcium in the wall appear very bright on a CT scan and larger than they are. The channel beside them is then hard to trace. The amount is described by the Agatston score.

Tesche et al. divided 314 patients of the registry with 482 vessels by this score (Tesche et al. 2020 (abstract)). Their abstract contains two statements that have to be read together. Across all groups, the learned ratio was better than the visual assessment, 78% against 60% of the vessels [Tesche et al. 2020 (abstract), ¶4], and accuracy, sensitivity, and specificity did not differ significantly between the groups [Tesche et al. 2020 (abstract), ¶4]. With scores of 400 or more, however, the area under the curve was 0.71, against 0.85 with scores above 0 and below 400 [Tesche et al. 2020 (abstract), ¶4], and this difference was significant. Even there the learned ratio remained better than the visual assessment with 0.55 [Tesche et al. 2020 (abstract), ¶4]. Calcium therefore weakens the method and does not make it useless. The interval for the group with much calcium is wide, 0.57 to 0.85.

The calcium problem belongs to the image, and so it affects computed ratios as well. The FDA document of 2014 on the first program admitted in the United States, which it describes as a flow simulation, warns that the specificity may fall with scores above 1,000 [FDA De Novo DEN130045 (FFRCT v1.4), LIMITATIONS].

If the image is very poor, no ratio is produced at all. In two large collections, 3% and 8% of the scans [Zhu et al. 2026a, Section 4.1 Workflow integration, quality control, and failure modes] were rejected, mostly because the heart had moved [Zhu et al. 2026a, Section 4.1 Workflow integration, quality control, and failure modes]. Lecture 1 §7 gives further shares and explains why these patients must be counted.

**To remember.** Before you trust a ratio, look at the scan beside it. Much calcium at the narrowing, or a blurred vessel, puts the traced channel in doubt, and no later step can repair that.

### Networks without a flow model

The detour through a solver is not the only way. A network can also be trained on images with the ratio from the wire as the answer. It then contains no equation of the flow and no assumed resistance. It is the real rival of the learned copy, because it could in principle also learn from the images what the solver leaves out.

Peters et al. tested such a network on 322 vessels of 275 patients from two hospitals [Peters et al. 2026, Abstract]. It receives images along the vessel and answers only whether the ratio is at most 0.80. It had been trained on scans labelled with measured ratios [Peters et al. 2026, CT-FFRAI model]. Of the 224 vessels with a measured FFR, it classified 83% correctly when a senior radiologist had checked the centre line of the vessel [Peters et al. 2026, Diagnostic value of CT-FFRAI] and 79% with a junior one. These two values did not differ significantly [Peters et al. 2026, Diagnostic value of CT-FFRAI]. Without any check the share fell to 61% [Peters et al. 2026, Diagnostic value of CT-FFRAI]. In this group, the answer “never significant” would have been right in 70%. By this count, the checked network was better than the rule, and the unchecked one was worse. Calcium was the only factor examined with a significant effect on the accuracy [Peters et al. 2026, Effect of patient- and CCTA image-related factors].

> **Calculation.** The rule “never significant” in this group: Narrowings above 0.80 on the wire: 224 − 68 = 156; 156 ÷ 224 = 70%

The 83% lie close to the 78% of the registry, but the patients were different, so the two values do not rank the methods. The text we read does not say whether patients of the two hospitals had taken part in the training.

**To remember.** A network without a flow model needs measured ratios for training, while a copy needs only computing time. To compare the two, apply both to the same vessels, and count the work of the person who prepares the input.

## 4. Trials of treatment guided by the ratio

**In short.** In three randomised trials, a strategy with the ratio from CT led to fewer catheter examinations without a finding or consequence. In TARGET, about 40% of this difference arises because more patients were treated, by our count. None showed fewer serious events, or a clearer relief of symptoms. In two of them more patients received a stent or an operation. Only in TARGET is the ratio described as a learned one. The ratio from X-ray images is another method, with mixed results of its own.

A ratio that is right in four of five vessels can be useful or not, depending on what is done with it. This is examined by trials in which patients are assigned by chance to one of two strategies. Such a trial tests the whole procedure against the care it is compared with. It does not test the accuracy of the ratio (see Lecture 1 §4).

### Three trials of strategies with the ratio from CT

The three trials asked different questions of different patients:

|                    | TARGET, 2023                                                                                                          | FORECAST, 2021                                                                                                                                         | PRECISE, 2023                                                                                                                                       |
|:-------------------|:----------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------|
| **Patients**       | 1,216 with stable disease and narrowings of 30 to 90% [Yang et al. 2023 (TARGET, abstract), ¶4], 6 hospitals in China | 1,400 with stable chest pain, 11 clinics [Curzen et al. 2021 (FORECAST), Results] in the United Kingdom                                                | 2,103 at 65 sites [Douglas et al. 2023 (PRECISE), Participants and Characteristics] in North America and Europe, with symptoms and no known disease |
| **Ratio**          | learned, calculated in the hospital                                                                                   | computed, by a model of fluid dynamics [Curzen et al. 2021 (FORECAST), Introduction]                                                                   | from CT, the paper does not describe the program                                                                                                    |
| **Strategy**       | Catheter examination if the ratio is 0.80 or less, otherwise drugs                                                    | CT for all, ratio from a narrowing of 40% [Curzen et al. 2021 (FORECAST), Randomization groups]                                                        | No test at minimal risk, otherwise CT, with the ratio for narrowings of 30 to 90% [Douglas et al. 2023 (PRECISE), Precision Strategy Intervention]  |
| **Compared with**  | Standard care [Yang et al. 2023 (TARGET, abstract), ¶4]                                                               | Usual care, in which 63% also had CT first [Curzen et al. 2021 (FORECAST), Initial tests]                                                              | Usual testing, chosen by the site [Douglas et al. 2023 (PRECISE), Precision Strategy Intervention]                                                  |
| **Main end point** | Catheter examination without a relevant narrowing or without treatment, within 90 days                                | Costs over 9 months [Curzen et al. 2021 (FORECAST), Trial endpoints]                                                                                   | Catheter examination without a relevant narrowing, death, or infarction, within a year [Douglas et al. 2023 (PRECISE), Outcomes and Follow-Up]      |
| **Result**         | 28% against 46% [Yang et al. 2023 (TARGET, abstract), ¶4] of those examined with a catheter                           | £1,605 against £1,491, difference £114, 95% interval −£112 to +£337 [Curzen et al. 2021 (FORECAST), Primary endpoint: total cardiac costs at 9 months] | 4.2% against 11.3%, adjusted hazard ratio 0.29, 95% interval 0.20 to 0.41 [Douglas et al. 2023 (PRECISE), Primary Net Effectiveness End Point]      |

Randomised trials of strategies with the pressure ratio from CT. TARGET is known to us from its abstract and its published design.

Sources: TARGET (Yang et al. 2023 (TARGET, abstract)) (Yang et al. 2020 (TARGET design)), FORECAST (Curzen et al. 2021 (FORECAST)), and PRECISE (Douglas et al. 2023 (PRECISE)).

A hazard ratio compares how frequently an event occurs over time in two groups. Below 1 it favours the first group, and an interval that includes 1 leaves the direction open. Figure 2 shows two outcomes that all three trials reported in a similar way.

**Figure 2.** The strategies with the ratio led to fewer catheter examinations without a finding or consequence, and to no fewer treatments. Each row compares the two groups of one trial, as patients of every 100 who were assigned to the group. A green line means fewer patients with the ratio, a red line more. *Try:* compare the direction of the two rows of TARGET, and then of PRECISE. *Simplified:* shares without intervals. In TARGET, “without consequence” includes examinations that found a relevant narrowing but were followed by no treatment within 90 days. In the other two trials, only examinations without a relevant narrowing count.

**TARGET** tested a learned ratio. The published shares refer to patients who were examined with a catheter, and fewer were examined with the ratio, 69% against 79% [Yang et al. 2023 (TARGET, abstract), ¶4]. The two groups that are compared were therefore no longer formed by chance alone. Counted among all patients who were assigned, 20% against 37% had an examination without consequence. The difference of 17 percentage points is almost the same as the published one of 18, so the result does not depend on this choice.

> **Calculation.** Catheter examinations without consequence, of all patients in each group: With the ratio: 119 of 608 = 20%; Usual care: 223 of 608 = 37%; Difference: 17 percentage points, 95% interval 12 to 22

> **Calculation.** Interval of the published difference: 119 of 421 = 28.3%, 223 of 483 = 46.2%; Difference: 18 percentage points, 95% interval 12 to 24

It does depend on the definition of the end point. An examination counts as without consequence if no treatment follows, so the number falls by itself when more patients are treated. The published counts show both effects. Of the 104 patients by whom the two groups differ, 62 are due to fewer examinations and 42, about 40%, to more treatments. Only the first part consists of examinations that did not take place. The second is a gain only if the additional treatments helped the patients. The design of 2020 had named a narrower end point, only the examinations without a relevant narrowing [Yang et al. 2020 (TARGET design), Endpoint of the study]. More treatments do not lower this number. The abstract gives no separate result for it, and we do not know when and why the end point was changed.

> **Calculation.** The two parts of the difference in TARGET: Examined and not treated: 421 − 302 = 119 with the ratio, 483 − 260 = 223 with usual care; Fewer examinations: 483 − 421 = 62; More treatments: 302 − 260 = 42; Together: 62 + 42 = 104 = 223 − 119, of which 42 are 40%

The other results are mixed. The costs tended to be lower with the ratio, but the interval of the difference includes zero [Yang et al. 2023 (TARGET, abstract), ¶4]. More patients were treated with a stent or an operation, 50% against 43% [Yang et al. 2023 (TARGET, abstract), ¶4]. The hazard ratio for serious events within a year was 0.88, with an interval from 0.59 to 1.30 [Yang et al. 2023 (TARGET, abstract), ¶4], so neither a benefit nor a harm is shown. Symptoms and quality of life improved to a similar degree in both groups [Yang et al. 2023 (TARGET, abstract), ¶4]. In the usual care of this trial, the first test was in most cases an exercise test with an electrocardiogram [Douglas et al. 2023 (PRECISE), Discussion], according to the authors of PRECISE. In a hospital with other tests the gain can be smaller or larger. In PRECISE, where only 11% of the comparison group [Douglas et al. 2023 (PRECISE), Trial Intervention: Initial Testing] began with such an exercise test, the difference was large as well.

What was the network of TARGET trained on?

The published design gives two answers. In the methods it predicts simulated ratios along the centre line [Yang et al. 2020 (TARGET design), Measurement]. In the discussion it is said to have learned from invasive measurements [Yang et al. 2020 (TARGET design), Discussion]. In the first case it is a copy as in §2, in the second a network as at the end of §3. We cannot resolve this from the texts we hold.

**FORECAST** found no saving. The interval of the difference in costs includes zero. As in TARGET, fewer patients had a catheter examination, 136 against 175 [Curzen et al. 2021 (FORECAST), Tests and revascularization procedure at 9 months] of about 700 in each group, and fewer of these examinations were without a relevant narrowing, 30 against 62 [Curzen et al. 2021 (FORECAST), Tests and revascularization procedure at 9 months]. The number of treatments was similar, with 15% against 14% [Curzen et al. 2021 (FORECAST), Tests and revascularization procedure at 9 months]. Serious events occurred in 10.2% and 10.6% [Curzen et al. 2021 (FORECAST), Major adverse cardiac and cerebrovascular events at 9 months]. An infarction was the reason for a hospital stay in 9 patients with the strategy and 3 with usual care [Curzen et al. 2021 (FORECAST), Tests and revascularization procedure at 9 months], which is not a significant difference. The relief of symptoms did not differ [Curzen et al. 2021 (FORECAST), Quality of life and angina status]. The authors point out that most patients in the comparison group had a CT scan as well, so that the difference between the two strategies was small [Curzen et al. 2021 (FORECAST), Discussion]. The trial had an unrestricted grant from HeartFlow [Curzen et al. 2021 (FORECAST), Trial design and oversight], the maker of the first approved program.

**PRECISE** shows the largest difference in its main end point. Almost all of it comes from one component, catheter examinations without a relevant narrowing, with 27 against 107 patients [Douglas et al. 2023 (PRECISE), Primary Net Effectiveness End Point]. Death or infarction occurred in 18 and 12 patients [Douglas et al. 2023 (PRECISE), Primary Net Effectiveness End Point]. The hazard ratio of 1.52, with an interval from 0.73 to 3.15 [Douglas et al. 2023 (PRECISE), Secondary Safety End Points], is too uncertain to show harm or to exclude it. The same is true of infarctions alone, with 13 against 5 patients, hazard ratio 2.65, interval 0.96 to 7.36 [Douglas et al. 2023 (PRECISE), Primary Net Effectiveness End Point]. Treatments were more frequent, 9.2% against 5.2% [Douglas et al. 2023 (PRECISE), Secondary Efficiency End Points].

Infarctions, drugs, and subgroups in PRECISE

The authors name several reasons against a causal link [Douglas et al. 2023 (PRECISE), Discussion] between the strategy and the infarctions, among them a smaller difference between the patients who were examined as planned. With the strategy, more patients took drugs that lower the blood lipids, 50% against 42% [Douglas et al. 2023 (PRECISE), Discussion]. The effect on the main end point seemed larger where a catheter examination had been planned as the first test [Douglas et al. 2023 (PRECISE), Primary Net Effectiveness End Point, ‘Primary End Point and Additional Clinical Events Ac…].

The strategy of PRECISE also contained a risk score, by which some patients had no test at all, and the CT scan itself. The authors write that the effects of the parts cannot be separated [Douglas et al. 2023 (PRECISE), Limitations].

**What the open design allows.** TARGET was planned as an open-label [Yang et al. 2020 (TARGET design), Study aim] trial, and so was FORECAST [Curzen et al. 2021 (FORECAST), Trial design and oversight]: doctors and patients knew the group. Whether a catheter examination or a treatment follows is a decision of these doctors. Fewer examinations therefore show that the doctors followed the ratio, and not that its value was right. A program that showed 0.90 for every patient would also reduce them. Its errors could show in the later symptoms and events, and for rare events the trials were too small.

Taken together, the three trials support a limited statement. With the strategies, fewer patients had a catheter examination that found no relevant narrowing or led to no treatment. The strategies have not been shown to prevent infarctions or deaths, and the trials were not large enough to exclude small effects in either direction. Whether the additional treatments in TARGET and PRECISE were a benefit is open, because neither symptoms nor events show it. No trial that we hold compares a learned ratio with a computed one.

A calculation afterwards: CRESCENT

Nous et al. asked what a learned ratio would have changed in patients who had already been treated without it (Nous et al. 2020 (CRESCENT)). In two earlier trials, 372 patients had been assigned to a strategy that began with CT. Of these, 53 had a narrowing of at least 50%, and the ratio could be calculated in 42 of them [Nous et al. 2020 (CRESCENT), Results]. If only patients with a ratio of 0.80 or less had been examined with a catheter, the share of examinations would have fallen from 60% to 47% [Nous et al. 2020 (CRESCENT), Potential impact of CT-FFR on ICA and revascularization]. The initial plan would have changed in 30 of the 53 patients [Nous et al. 2020 (CRESCENT), Results].

The study also shows the price of such a rule. Three patients with a ratio above 0.80 were later treated with a stent or an operation [Nous et al. 2020 (CRESCENT), Potential impact of CT-FFR on ICA and revascularization], and two infarctions occurred in patients with such a ratio [Nous et al. 2020 (CRESCENT), Safety]. So few cases do not show whether the ratio was wrong. The doctors did not know the ratios [Nous et al. 2020 (CRESCENT), Limitations], and the study did not compare them with the wire.

**To remember.** A calculation afterwards shows how many decisions a rule would touch. Whether the changed decisions would have been better is known only after a trial.

**To remember.** Read a trial of a strategy with four questions. What did the other group receive? Which part of the end point made the difference? Could the end point improve without a benefit, for example because more patients were treated? What happened to the results that were not in the end point? Fewer needless examinations are a gain, and they are not the same as fewer infarctions.

### The ratio from angiograms

During a catheter examination, X-ray films of the arteries are taken while a dye passes through them. A ratio can also be calculated from these films. The aim is to avoid the wire, not the catheter, so the results below do not apply to the ratio from CT.

The input differs in an important way. The films show how fast the dye moves, so an estimate of the flow velocity [Andersen et al. 2023 (FAVOR III Europe Japan design), Introduction] of this patient is available. A CT scan taken at one moment lacks it (§5).

Several trials compared the results for patients. Some of them were planned as trials of **non-inferiority**. They ask whether the new strategy is at most a little worse than the old one. The margin that is still accepted is fixed in advance, and the whole confidence interval has to stay below it. “Non-inferior” thus does not mean “equally good”. In the two trials of the table that showed it, the margin would have accepted 42% and 49% more events than in the comparison group.

> **Calculation.** Additional events that the margins accept: FLAVOUR II: margin 2.5 points at 6.0% events, 2.5 ÷ 6.0 = 42%; ALL-RISE: margin 3.5 points at 7.1% events, 3.5 ÷ 7.1 = 49%

All end points in the table are combinations of deaths, infarctions, and further procedures within one year, with small differences between the trials.

| Trial                                                                                    | Program and patients                                                                                                  | Compared with                                                                   | Events                                                                                                                                                                   | Difference and conclusion                                                                                                                                                                    |
|:-----------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| FAVOR III China, 2021 (Xu et al. 2021 (FAVOR III China, abstract))                       | QFR, 3,825                                                                                                            | Visual assessment of the films [Xu et al. 2021 (FAVOR III China, abstract), ¶4] | 5.8% against 8.8% [Xu et al. 2021 (FAVOR III China, abstract), ¶4]                                                                                                       | −3.0 points, 95% interval −4.7 to −1.4 [Xu et al. 2021 (FAVOR III China, abstract), ¶4]: better                                                                                              |
| FAVOR III Europe, 2024 (Andersen et al. 2024 (FAVOR III Europe, abstract))               | QFR, 2,000                                                                                                            | Pressure wire                                                                   | 6.7% against 4.2% [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4]                                                                                                | +2.5 points, 90% interval 0.9 to 4.2 [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4], margin 3.4: non-inferiority not met [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4]    |
| FLAVOUR II, 2025 (Hu et al. 2025 (FLAVOUR II, abstract))                                 | QFR or its variant based on Murray’s law [Yang et al. 2026 (FLAVOUR II by lesion characteristics), Procedures], 1,839 | Ultrasound inside the vessel                                                    | 6.3% against 6.0% [Hu et al. 2025 (FLAVOUR II, abstract), ¶4]                                                                                                            | +0.2 points, upper bound 2.4, margin 2.5: non-inferior                                                                                                                                       |
| ALL-RISE, 2026, news page (American College of Cardiology 2026 (ALL-RISE news page))     | FFRangio, 1,930                                                                                                       | Pressure wire                                                                   | 6.9% against 7.1% [American College of Cardiology 2026 (ALL-RISE news page), ALL-RISE: AI-Supported Coronary Flow Assessment Performs Similarly to Gold-Standard Wire-…] | no interval on the page, margin 3.5 [Redfors et al. 2025 (ALL-RISE design), Abstract]: non-inferior                                                                                          |
| PIONEER IV, 2026, news page (American College of Cardiology 2026 (PIONEER IV news page)) | QFR, 2,130                                                                                                            | Usual care                                                                      | 7.4% against 6.1% [American College of Cardiology 2026 (PIONEER IV news page), PIONEER IV: Angiography-Derived FFR vs. Usual Care in Patients Undergoing PCI]            | +1.3 points, margin 3.2: non-inferiority not met [American College of Cardiology 2026 (PIONEER IV news page), PIONEER IV: Angiography-Derived FFR vs. Usual Care in Patients Undergoing PCI] |

Trials of the ratio from angiograms. The numbers of the first three come from abstracts.

The trials differ in the comparator, the program, the patients, and the margin at the same time, so the pattern cannot be traced to one of them. The calculated ratio did better than the eye in China. It did worse than the wire in Europe, where the authors see no support for its use if a measurement with the wire is possible [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4]. Another program reached non-inferiority to the wire in ALL-RISE. In FLAVOUR II, fewer arteries were treated with the ratio than with ultrasound, 69.5% against 81.0% of those examined [Hu et al. 2025 (FLAVOUR II, abstract), ¶4], with a similar number of events. Whether the program or the patients made the difference is open, so a result for one program should not be carried over to another, as in §2. In PIONEER IV, non-inferiority to usual care held in an interim analysis and not in the final one. None of the five trials is described as a test of a ratio that a network has learned, although the news page on ALL-RISE speaks of support by artificial intelligence (see the box).

Details of three trials, and whether the programs are learned

**PIONEER IV, interim and final.** An interim analysis of the first 1,270 patients found 6.9% against 6.8%, and non-inferiority [Serruys et al. 2026 (PIONEER IV), ¶13]. Its authors wrote that this had to be confirmed in all patients [Serruys et al. 2026 (PIONEER IV), ¶15]. It was not. The news page of the final result calls 3.44% the absolute risk difference [American College of Cardiology 2026 (PIONEER IV news page), PIONEER IV: Angiography-Derived FFR vs. Usual Care in Patients Undergoing PCI], although the two shares differ by 1.3 points. We read 3.44 as the upper end of the interval, which lies above the margin of 3.2. Failing to show non-inferiority is not proof of inferiority. Among the patients who were treated according to the plan, the shares were 5.5 and 5.3%, and non-inferiority held [American College of Cardiology 2026 (PIONEER IV news page), PIONEER IV: Angiography-Derived FFR vs. Usual Care in Patients Undergoing PCI]. This group, however, is no longer formed by chance alone. One of the investigators explains the higher rate mainly by infarctions in the region of arteries that had not been treated, and by departures from the ratio and the planned stent [American College of Cardiology 2026 (PIONEER IV news page), PIONEER IV: Angiography-Derived FFR vs. Usual Care in Patients Undergoing PCI].

> **Calculation.** Difference between the two arms: 7.4 − 6.1 = 1.3 percentage points

The usual care was a strong opponent as well, since doctors there used a pressure wire or a calculated ratio in 41% of the narrowings [Serruys et al. 2026 (PIONEER IV), ¶10] in the interim analysis. The authors place this between the 100% of FAVOR III Europe and the 0% of FAVOR III China [Serruys et al. 2026 (PIONEER IV), ¶14] and see in it a reason for the different results. ALL-RISE, which also compared with the wire, does not fit this order.

**FAVOR III Europe after two years.** The shares of patients with an event were 9.7 and 7.4%, hazard ratio 1.34, interval 0.98 to 1.81 [Andersen et al. 2026 (FAVOR III Europe at 2 years, abstract), ¶4]. The difference had arisen in the first year, and in the second the shares were the same [Andersen et al. 2026 (FAVOR III Europe at 2 years, abstract), ¶4].

**Learned or classical?** The abstract of the European trial calls QFR a computational method based on angiography [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4], and a review counts it among the methods with a simplified relation of pressure and flow [Zhu et al. 2026a, Section 3.1.2 Fast physics and reduced-order formulations for imaging-derived FFR]. The design paper of ALL-RISE says that FFRangio calculates the flow with a model of resistances, and uses artificial intelligence to reduce the manual steps [Redfors et al. 2025 (ALL-RISE design), Abstract]. For FLAVOUR II, both programs belong to the QFR family, and the paper that names them says nothing of a learned part. The news page on ALL-RISE, which speaks of support by artificial intelligence, should be read with this in mind.

**To remember.** Wait for the final analysis of a trial. An interim result can lie on the other side of the margin.

**To remember.** Before you compare two trials, compare their comparators and their programs. “Not much worse than usual care”, “not much worse than the wire”, and “better than the eye” are three different results, and the margin says what “not much” means.

### What follows for the second patient

Under the rule of TARGET, the second patient with a learned ratio of 0.86 would receive drugs and no catheter examination [Yang et al. 2020 (TARGET design), Treatment arms]. In FORECAST, only 4 of 94 patients with a ratio above 0.80 [Curzen et al. 2021 (FORECAST), Initial tests] were examined with a catheter. No trial found a proven excess of serious events in the groups treated in this way. The intervals are wide, and in FORECAST and PRECISE the number of infarctions was higher, though not significantly.

The average includes patients whose true ratio was lower than the calculated one. How many there were, and what became of them, the trials do not say, because patients above 0.80 were usually not measured. For patients like this one, the trials show that the strategy leads to fewer catheter examinations. They leave open whether it leads to more or fewer infarctions, and they do not show that 0.86 is right.

**To remember.** Use a trial to choose a strategy for a group, and the errors of §1 and §3 to judge a single value. If the symptoms persist although the ratio is above 0.80, the question is open again, and the resistance of the small vessels is one of the reasons to consider.

## 5. Where physics could help

**In short.** Equations of the flow can be used in the training of a network. For the loss in the narrowing they add little that a solver does not already provide. What is missing is information about the small vessels and a more exact shape of the channel, and an equation alone contains neither. A flow measured in the patient would supply the first. The closer the ratio is to 0.80, the more accurate the measurement has to be. In a pilot study of 84 vessels with X-ray images, a flow velocity measured from the films improved the agreement with the wire only a little.

A physics-informed network is trained so that its output obeys the equations of the flow (pn1 introduces the method). For coronary arteries the hope is that such a network needs fewer solved cases or measurements. §1 showed where the uncertainty of the ratio comes from. This allows one to ask which part of it an equation can reduce.

### The loss in the narrowing

For a given shape, flow, and resistance, the equations determine the ratio. Solvers find it, and so do networks that are trained on the equations. Xie et al. tested a physics-informed operator, a network that accepts a new vessel without new training, on X-ray images of 215 vessels from 184 persons [Xie et al. 2025 (abstract), ¶4] and compared it with the wire. We hold only the abstract, but a review reports the numbers. The operator classified 91.6% of the vessels correctly, a flow simulation 92.1%, and a physics-informed network trained for each case 92.6% [Zhu et al. 2026a, Section 3.3.2 Beyond classic PINNs: Neural operators and hybrid frameworks]. If all 215 vessels were tested, these differences amount to one and two vessels. The gain is time. The operator needed less than a second, the simulation 200 seconds [Zhu et al. 2026a, Section 3.3.2 Beyond classic PINNs: Neural operators and hybrid frameworks], and the network that was trained for each case was the slowest, with 480 seconds. The review names neither the solver nor the computers.

> **Calculation.** The differences in numbers of vessels, if all 215 were tested: Simulation against operator: (0.921 − 0.916) × 215 = 1 vessel; PINN against operator: (0.926 − 0.916) × 215 = 2 vessels

Solver and network were thus about equally accurate. This does not show that they agree in every vessel, because each can be wrong in different ones. An equation in the training helps to reach this answer with fewer examples, or for a shape that no example resembles. For the same inputs, it does not change the answer that the equations determine.

**To remember.** If a physics-informed network is as accurate as the solver, count it as another solver and compare the time, which can be shorter or longer. Look for a gain in accuracy only where it uses information that the solver did not have.

### Information about the small vessels

The equations hold for every value of the resistance. With 23.6 as well as with 17.5 mmHg·s/mL there is a flow that satisfies all of them. The review puts it in general terms: several settings of the resistance can lead to plausible pressures [Zhu et al. 2026a, Section 3.3.1 Classic PINNs and challenges], so that additional measurements or prior knowledge are needed. pn5 §2 treats this question in general: which quantities do the data determine?

The model of Zhang et al. shows what a network does with it in practice (Zhang et al. 2024 (MICCAI)). It calculates pressures from X-ray films, and its training combines the flow equations with a second term that compares the output with measurements or results of simulations [Zhang et al. 2024 (MICCAI), Section 2.2 Variational Field Constraint Learning Method]. The authors give the reason themselves. With the equations alone, the network may approach the true solution from various directions [Zhang et al. 2024 (MICCAI), Section 2.2 Variational Field Constraint Learning Method], and the measurements are added to address this. In the 180 patients, the resistance at the ends of the vessels was calculated with the law of Poiseuille [Zhang et al. 2024 (MICCAI), Section 3.1 Materials and Experiments Setup], and the flow at the entrance was taken as proportional to the diameter. Another passage also names a count of film frames, the TIMI count [Zhang et al. 2024 (MICCAI), Section 2.2 Variational Field Constraint Learning Method], which uses the movement of the dye. Some information about the flow of the patient may therefore have entered the resistance. The paper reports a smaller error of the pressure than for simulations and attributes this to the form of the equations and to the measurements [Zhang et al. 2024 (MICCAI), Section 3.1 Materials and Experiments Setup] together. It does not state how the patients were divided between training and test, and it gives no share of vessels on the right side of 0.80.

What would a measurement have to achieve? The formula of §1 gives an answer, because a known flow makes the resistance unnecessary. The loss in the narrowing follows directly from the flow.

Suppose that the maximal flow of the second patient could be measured, and that it is 4.57 mL/s. The formula then gives a ratio of 0.80, without any assumption about the small vessels. If the measurement is 10% too high, the result is 0.76, and if it is 10% too low, 0.83. A flow with an error of 10% is thus better than a resistance that is wrong by a quarter, but it still does not settle a case at the limit. Farther from the limit less accuracy is enough. If the true ratio is 0.86, the flow may be measured 24% too high before the result falls to 0.80.

> **Calculation.** The ratio from a measured flow: Flow 4.57 mL/s: ratio 1 − 0.203 = 0.80; 10% too high, 5.03 mL/s: 1 − 0.240 = 0.76; 10% too low, 4.12 mL/s: 1 − 0.169 = 0.83

> **Calculation.** How accurate the flow has to be farther from the limit: With a ratio of 0.86 the flow is 3.66 mL/s; 0.80 is reached at 4.54 mL/s; 4.54 ÷ 3.66 = 1.24

The channel, by contrast, matters more with a measured flow. If it is traced at 1.33 mm instead of 1.50 mm, the result for 4.57 mL/s is 0.65 instead of 0.80. If the program is given the resistance of 17.5 mmHg·s/mL and not the flow, the same error lowers the ratio only to 0.71, because a narrower channel then also reduces the calculated flow.

> **Calculation.** A channel traced at 1.33 mm, with a measured flow of 4.57 mL/s: Friction: 1.52 × 4.57 = 6.9 mmHg; Eddies: 1.33 × 4.57² = 27.8 mmHg; Ratio: 1 − 0.347 = 0.65

> **Calculation.** The same channel, with a given resistance of 17.5 mmHg·s/mL: Flow for which the pressures add up to 100 mmHg: 4.096 mL/s; Loss: 1.52 × 4.096 + 1.33 × 4.096² = 28.53 mmHg; Ratio: 1 − 0.2853 = 0.71

Films of the dye contain such information, since its movement depends on the velocity. How much it brings was tested in the pilot study of FAVOR, which we know from its abstract (Tu et al. 2016 (FAVOR pilot, abstract)). The ratio was calculated for 84 vessels in 73 patients [Tu et al. 2016 (FAVOR pilot, abstract), ¶4] from X-ray images in three ways: with an assumed velocity, with one estimated from the dye without the drug, and with one measured from the films under the drug, at maximal flow. Compared with the wire, 80%, 86%, and 87% [Tu et al. 2016 (FAVOR pilot, abstract), ¶4] of the vessels were on the right side of 0.80. “Never significant” would have been right in 68%. The standard deviation of the difference from the wire was 0.068, 0.059, and 0.065 [Tu et al. 2016 (FAVOR pilot, abstract), ¶4].

> **Calculation.** The pilot study in numbers of vessels: The rule “never significant”: (84 − 27) ÷ 84 = 68%; From the assumed to the measured velocity: (87% − 80%) × 84 = 6 vessels

Information about the flow thus helped, but less than the calculation of §1 may suggest. The area under the curve rose by 0.04 from the assumed to the estimated velocity [Tu et al. 2016 (FAVOR pilot, abstract), ¶4], and the velocity measured under the drug brought no further gain. Most of the disagreement with the wire remained when the flow was measured. It must have other causes, such as the traced channel, the error of the measured flow, or the wire itself. The group is small, the intervals overlap, and CT images were not tested.

That the films show the movement of the dye may still be an advantage of the ratio from angiograms, but they require the catheter. For CT, the flow would have to come from another examination. The review also describes methods that use a pressure measured in the artery to determine the flow and the resistance [Zhu et al. 2026a, Section 3.1.2 Fast physics and reduced-order formulations for imaging-derived FFR]. They answer a different question, because the ratio is then already known.

**To remember.** Direct the effort at a measurement of the flow and at the traced channel, and only then at the network. Before you build on such a measurement, calculate how accurate it has to be for the decision. Then test in the same vessels, against the wire, how much it improves the result.

### Training without solved cases

An equation can help in another way. Sun et al. trained a network on 200,000 artificial coronary arteries, with simplified flow equations in place of solved cases, and then adapted it to predict later heart events from the shape of 634 narrowed arteries. In the authors’ own test, the area under the curve was 0.72, against 0.68 for the same network without this preparation [Sun et al. 2025, Learning from anatomically diverse synthetic data improves future cardiovascular events p…]. fm1 §7 in the series on foundation models judges how far this difference can be trusted. The paper notes that its pressure ratios may not match the measured ones precisely [Sun et al. 2025, Predicted pressure patterns and FFR curves enable explainability in PINS-CAD]. The study is about predicting events, not about calculating the ratio.

Two further physics-informed models known from a review

We know the following two only from the review of Zhu et al. (Zhu et al. 2026a).

- **A network for each artery, in three dimensions.** Compared with the wire, the mean error was 1.2, 2.3, and 2.8% in three arteries [Zhu et al. 2026a, Section 3.3.1 Classic PINNs and challenges]. Three cases show that the method can work. They say nothing about its reliability.
- **A graph network with flow equations.** In 183 arteries, the correlation with the wire was 0.89 with X-ray images and 0.88 with CT [Zhu et al. 2026a, Section 3.3.2 Beyond classic PINNs: Neural operators and hybrid frameworks]. The review does not say how the 40 arteries with CT were selected or how the resistance was set.

The correlations are higher than the 0.73 of the network of 2016. They come from other patients, and a correlation depends on how widely the values are spread in the group (see Lecture 1 §5).

**To remember.** Do not rank methods by correlations from different groups. Ask for the differences from the wire, in units of the ratio, and for the results between 0.70 and 0.90.

**To remember.** An equation can replace examples. It cannot replace a measurement of the patient. For the ratio from CT the examples are cheap, since a solver produces them. The measurement of the flow is missing, and the traced channel remains uncertain. The pilot study suggests that one of the two alone may bring little.

## 6. Wall shear stress and plaque

**In short.** Wall shear stress is the friction of the blood on the wall of the vessel. It is studied because plaques seem to grow where it is unusual. In patients it is calculated and not measured, so a network can only be compared with a simulation. In one study the mean error was as large as the stress in many healthy parts of the arteries.

The ratio describes the consequences of a narrowing that is already there. A second quantity is studied in the hope of recognising earlier where the disease will progress.

Wall shear stress is the force of the flowing blood along the wall, divided by the area, and is given in pascals (Pa). It seems to play a central part in the beginning and the development of plaques [Alamir et al. 2024, Section 1 Introduction]. In a narrowing it is high, and in slow or wide regions it is low. Measuring it in a living person is impractical [Alamir et al. 2024, Section 1 Introduction], so it is calculated from the shape and the flow.

This changes the meaning of a test. For the pressure ratio, there is the wire. For the wall shear stress, the reference is a simulation, with an assumed or estimated flow. A network trained on such simulations can at best reproduce them.

### An example with 50 patients

Alamir et al. trained a network on simulated vessels of 40 patients and on artificial variants of them, and tested it on 10 others. This was repeated five times, so that every patient was tested once. The vessels had been reconstructed from X-ray films, and the flow was estimated from the movement of the dye [Alamir et al. 2024, Section 2.1 Patient data, ‘2.1.2 Computational fluid dynamics data’]. The network answers in 35 milliseconds, where a simulation takes between 20 minutes and 3 hours [Alamir et al. 2024, Section 3.1 Overall model assessment]. The simulations were computed with a commercial solver, ANSYS [Alamir et al. 2024, Section 2.2 Synthetic data generation]. The paper names a graphics card for the network and no computer for the simulations.

The mean error is 2.0 Pa [Alamir et al. 2024, Section 3.1 Overall model assessment], or 6% of the range from the smallest to the largest value [Alamir et al. 2024, Section 3.1 Overall model assessment]. The 6% sounds small because a few very high values in the narrowings make the range wide. The authors give two scales for comparison. For arteries in general they cite 1 to 7 Pa, and for straight arteries 1.5 to 2.5 Pa [Alamir et al. 2024, Section 4 Discussion]. In the open part of an average vessel of their study, a simple formula gives about 1.6 Pa.

> **Calculation.** Wall shear stress of the open part of an average vessel of the study: Steady flow in a straight tube: 8 × viscosity × mean velocity ÷ diameter; 8 × 0.0035 Pa·s × 0.13 m/s ÷ 0.00232 m = 1.6 Pa

The mean error of 2 Pa is as large as these normal values. It is an average over all points, and errors were higher in the narrowings, so the error in a quiet region may be smaller. The paper does not give it separately. For the average, smallest, and largest values of short vessel segments, the difference from the simulation lay mostly between −3.6 and +3.4 Pa [Alamir et al. 2024, Section 4.2 Model results]. The authors write themselves that this may matter where the stress is low [Alamir et al. 2024, Section 4.2 Model results], and that it is good in narrowings, where the simulations reach over 70 Pa. Low stress, however, is what another paper on coronary arteries connects with the growth of plaques, and it calls values below about 1 Pa pathologically low [Luo et al. 2026, Motivation]. If the errors in such regions are as large as the average, the network cannot reliably recognise them. The paper does not show whether they are. Its authors observed that the values tend to be too high outside the narrowings [Alamir et al. 2024, Section 3.2 Patient-level WSS prediction], which would hide low stress.

At the narrowing, the network differed from its simulation about as much as two simulation programs differ from each other in another study [Alamir et al. 2024, Section 4.2 Model results]. In that study, however, the shapes of the vessels had also been reconstructed with two different programs [Alamir et al. 2024, Section 4.2 Model results], whereas the network and its simulation used the same shape. The result is favourable to the network, but less so than the equal numbers suggest. The spread also shows how uncertain the reference is. Lecture 6 §2 treats the spread between simulation teams.

**To remember.** Compare an error with the values on which a decision would depend, not with the largest value in the data. For wall shear stress, ask for the error where the stress is low.

Physical conditions in the training do not remove this difficulty either. Luo et al. added such conditions to a graph network. It was trained and tested on 1,000 artificial vessels made from those of 40 people [Luo et al. 2026, Physics-informed graph neural networks for real-time prediction of wall shear stress in s…], with a mean error of 1.05 Pa [Luo et al. 2026, Physics-informed graph neural networks for real-time prediction of wall shear stress in s…]. The division into training and test was made among the artificial vessels [Luo et al. 2026, Training configuration], so the test does not show the error for a new person. The reference is again a simulation, and the velocity at the entrance was prescribed and not measured in the person [Luo et al. 2026, CFD simulation setup].

**To remember.** A learned wall shear stress is a fast simulation. Whether the simulated value itself predicts the course of the disease has to be shown in patients who are followed over time. A fast copy can make such a study easier, but its agreement with the simulation does not replace it.

## 7. Summary

**In short.** The ratio from CT divides the pressure between a narrowing that is seen and small vessels that are not. A learned ratio inherits the assumption about the small vessels from its solver. It is right in about four of five vessels, and less reliable near 0.80 and with much calcium. Strategies with a ratio spare catheter examinations, and a benefit for symptoms or survival has not been shown.

- **The hidden resistance.** In the model of the second patient, a resistance of the small vessels 26% below the assumption moves the ratio from 0.86 to just below 0.80. The flow rises by a quarter, and the image is the same. A higher resistance has the opposite effect. In 108 patients with measurements, about one in six lay that far below the median, by our estimate. How much of this spread a program captures is not known, and in one study a much higher resistance did not go with a higher ratio.
- **The traced channel.** A channel traced at 1.33 mm instead of 1.50 mm moves the computed value of this patient from 0.86 to just below 0.80 as well. Per cent for per cent, the smallest diameter of this narrowing counts about two and a half times as much as the resistance.
- **Copy and wire.** The network of 2016 copies its solver with an error of about 0.004. In the registry with 525 vessels, learned and computed ratio were equally accurate against the wire. Agreement with the solver alone does not show accuracy in patients.
- **One name, several methods.** Two commercial learned programs placed 35 and 47 of the same 216 vessels in the significant range.
- **Accuracy.** In the registry, 78% of the vessels were classified correctly, where always answering “not significant” would reach 60% and the visual assessment reached 58%. In the group with much calcium the area under the curve fell from 0.85 to 0.71. It remained better than the visual assessment.
- **Without a flow model.** A network trained on the wire reached 83% with the help of a radiologist and 61% without. Always answering “not significant” would have reached 70% in this group.
- **Trials with CT.** Catheter examinations without a finding or consequence became rarer in TARGET, FORECAST, and PRECISE. In TARGET, by our count, 42 of the 104 fewer cases are due to more treatments and not to fewer examinations. The main end point of FORECAST, the costs, did not improve. Treatments became more frequent in TARGET and PRECISE. No trial showed fewer serious events, and only in TARGET is the ratio described as a learned one.
- **Trials with angiograms.** The calculated ratio did better than the eye, and, depending on the program, worse than the wire or not notably worse. In PIONEER IV, non-inferiority to usual care held in the interim analysis and not in the final one.
- **Physics in the training.** Equations make training examples less necessary. They do not supply the resistance. A measured flow would, and an error of 10% in it moves the ratio of the second patient by 0.03 to 0.04. In a pilot study of 84 vessels with X-ray images, 80% were classified correctly with an assumed flow velocity and 87% with one measured from the films.
- **Wall shear stress.** The reference is a simulation. In one study the mean error of the network, 2.0 Pa, was as large as normal values in arteries.

## 8. Open questions

- **How far is the assumed resistance from the true one?** The measurements in §1 show how widely the resistance differs between patients. They do not show how much of this a program captures through the size of the muscle. It would take measurements of flow and pressure in many patients, compared with what the program assumes for each of them. We found no such comparison in our sources.
- **Why did a measured flow improve the ratio so little in the pilot study of §5?** Most of the disagreement with the wire remained. A study that also measures the channel from inside the vessel could separate the parts.
- **Can the flow be estimated from CT?** A series of images during the arrival of the dye contains information about it, as X-ray films do. Whether the accuracy needed near the limit is within reach, and at which radiation dose, our sources do not say.
- **What becomes of patients whose ratio lies just above 0.80?** They are usually not measured with the wire. A trial could measure a random part of them and follow all.
- **Does a learned ratio change decisions compared with a computed one?** The registry suggests equal accuracy. The remaining differences are speed and place, and a trial would have to show whether a result within the same visit helps the patient.
- **Is more treatment better treatment?** In TARGET and PRECISE more patients received a stent or an operation. A longer observation would be needed to see whether this prevents infarctions or only adds procedures.
- **Can a network learn the small vessels from the image?** A network trained on the wire is not bound to the assumption of a solver. It could in principle use signs in the heart muscle or in the vessels that correlate with the resistance. The study of §3 does not test this.

## 9. Check yourself

**Explain**

1.  Two patients have a narrowing of the same shape. The program shows 0.86 for one and 0.78 for the other. How can both be right?
2.  The small vessels of a patient are diseased and cannot widen. Why is the ratio measured with the wire higher than with healthy small vessels, although the patient is not healthier?

**Estimate**

3.  Use the narrowing of §1, with $a$ = 1.15, $b$ = 0.72, and 100 mmHg in the aorta. The maximal flow is measured as 3.0 mL/s. What is the pressure ratio, and which resistance of the small vessels does it imply? What would the ratio be if the true flow were 10% larger?
4.  The same narrowing in a patient with a flow of 5.0 mL/s: what is the ratio? Compare the change of the loss with the change of the flow.
5.  In a trial with 300 patients in each group, 200 patients of the first and 240 of the second have a catheter examination. It has no consequence in 25 and in 60 of them. Calculate the shares among those examined and among all who were assigned. Which comparison is protected by the random assignment?

**Diagnose**

6.  A company writes: “Our learned ratio agrees with the established simulation in 99% of the vessels and is therefore as accurate as the pressure wire.” What is wrong?
7.  A classifier for narrowings is right in 72% of 200 vessels, of which 60 are significant. Is this a good result?
8.  A press release says: “In the trial, the new strategy was non-inferior to usual care.” The difference is +1.0 points, the interval reaches from −1.1 to +3.1, and the margin fixed in advance was 2.5. Is the statement correct?

**Decide**

9.  A hospital wants to improve its learned ratio and can pay for one of two projects. The first trains the network on ten times as many artificial vessels. The second measures the flow in 100 patients and compares it with what the program assumes. Which do you recommend?
10. A colleague wants to use PRECISE as evidence that a new learned program improves the care of patients. What do you answer?

**Research**

11. Design a study that shows whether a learned ratio is worse than a computed one for patients near the limit. Name the patients, the comparison, the end point, and what has to be fixed in advance.

Answers

1.  The ratio depends on the flow, and the flow on the small vessels behind the narrowing. If one artery supplies more muscle, its small vessels together have a lower resistance and more blood passes the narrowing, so more pressure is lost there. In the model, a resistance 31% lower is enough. Both values are right only if the assumed resistances are.
2.  Less blood passes through the diseased small vessels. With less flow, the narrowing loses less pressure, and the ratio rises. It states how much the narrowing limits the flow, not how well the muscle is supplied. The muscle can lack blood because of the small vessels.
3.  The loss is 1.15 × 3.0 + 0.72 × 9.0 = 9.9 mmHg, so the ratio is 0.90. The remaining 90 mmHg drive 3.0 mL/s through the small vessels, which gives 30 mmHg·s/mL, more than the 23.6 assumed in §1. With 3.3 mL/s the loss is 11.6 mmHg and the ratio 0.88. So far from the limit, an error of 10% does not change the class.
4.  The loss is 1.15 × 5.0 + 0.72 × 25 = 23.8 mmHg, and the ratio is 0.76. Compared with question 3, the flow is 1.7 times as large and the loss 2.4 times, because the part lost in the eddies grows with the square of the flow.
5.  Among those examined: 25 of 200 = 12.5% and 60 of 240 = 25%. Among all assigned: 25 of 300 = 8.3% and 60 of 300 = 20%. The random assignment protects the second comparison. In the first, the strategy itself decided who belongs to the denominator.
6.  The agreement was measured against a simulation, not against the wire. The network shares the traced channel and the assumed resistance with the simulation, so both can be wrong together. At best it is about as accurate as the simulation, and how accurate that is has to be shown against the wire in similar patients. In the registry of §3, a copy with a correlation of 0.997 was right in 78% of the vessels.
7.  The number alone cannot tell. The answer “never significant” would be right in 140 of 200, or 70%, so 72% is no evidence of a useful classifier. It does not exclude one either. A classifier that recognises 54 of the 60 significant narrowings and 90 of the 140 others is also right in 72%, and it misses few. Ask for both shares, and for the interval of the 72%.
8.  No. The upper end of the interval, 3.1, lies above the margin of 2.5, so a difference larger than the accepted one is not excluded. This also does not show that the new strategy is worse, because the interval includes zero and negative values.
9.  The second, if the network copies its solver as closely as the one of 2016. The copying error is then probably much smaller than the uncertainty of the inputs, so more artificial vessels improve a part that is not the problem. Check this first. The measurement shows how wrong the assumption is, and for whom. It is not yet an improvement itself, and its own error has to be known. Do not promise much: in the pilot study of §5, a flow velocity measured from the films raised the share of right classes only from 80% to 87%. Measure the wire in the same vessels, so that the gain can be seen.
10. PRECISE tested a strategy with a risk score, CT, and a selective ratio, and its authors say that the parts cannot be separated. The paper does not describe the program as learned. Its result supports that strategy against that usual testing, mainly for needless catheter examinations. The new program first needs a comparison with the wire. If it is equal to the ratio used in PRECISE in the same patients, the trial becomes relevant, and a difference in patients treated remains to be shown.
11. One possible design: consecutive patients with a narrowing for which a ratio is wanted, including those with much calcium, and both ratios calculated from the same traced channel. All patients with either value between 0.70 and 0.90 are measured with the wire, whatever the programs say. The main end point is the difference between the two absolute deviations from the wire, with a margin fixed in advance. Missed significant narrowings and false alarms are reported for both. As a check of the end point, the deviation is also calculated for a fixed value of 0.80 in every vessel. In this narrow range such a useless answer can come close to a real program, and the margin must be small enough to exclude it. The programs, their versions, and the treatment of scans without a result must be fixed as well. Whether patients benefit is a second question and needs a trial in which the ratio decides about the treatment.

## 10. Limits of the evidence

**In short.** The main calculation uses a made-up vessel and a formula. The deviation of the resistance was chosen, and measurements show only that the resistance differs that much between patients, not that programs err by as much. Several important studies were available to us only as abstracts or news pages, and many were carried out or paid for by the makers of the programs.

- **The main calculation is an illustration.** It treats one straight vessel with a steady flow and leaves out branches and the pressure in the veins. If the flow in the artery changes, the pressure in the aorta is taken as unchanged. The solver of cm10 gives nearly the same ratio, but reaches the limit with a smaller deviation, 20% instead of 26%.
- **The 26% is not an error rate.** We chose the value because it leads to the limit. From the measurements of Gallinoro et al. we estimate that about one patient in six lies that far below the median. The estimate rests on the middle half of 108 values from one hospital and on the shape of their distribution. How frequently a program errs by 26% is unknown to us. The value also depends on the formula. If the loss in the eddies were 20% larger or smaller, a resistance 19% or 32% lower would reach the limit.
- **Abstracts only.** The network of 2016, the registry, its analysis by calcium, the results of TARGET, the operator of Xie et al., the pilot study of FAVOR, and the results of FAVOR III China, FAVOR III Europe, and FLAVOUR II were read as abstracts. For ALL-RISE and the final result of PIONEER IV we hold only news pages of the American College of Cardiology.
- **Interests.** All nine authors of the network of 2016 and four of the 17 authors of the registry had addresses at Siemens, the maker of the program. HeartFlow financed FORECAST without a role in its conduct, CathWorks financed ALL-RISE [Redfors et al. 2025 (ALL-RISE design), Design of the ALL-RISE trial], and Medis, a maker of QFR software [Andersen et al. 2023 (FAVOR III Europe Japan design), Study procedure, ‘QFR allocation’], contributed to the financing of FAVOR III Europe [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4]. PIONEER IV had a grant from a company [Serruys et al. 2026 (PIONEER IV), Funding] and technical support from Medis [Serruys et al. 2026 (PIONEER IV), Acknowledgement], and in FLAVOUR II another maker of QFR software, Pulse Medical, gave the licences free of charge [Yang et al. 2026 (FLAVOUR II by lesion characteristics), Disclosures]. Three authors of the measurements of Gallinoro et al. report payments or grants from companies [Gallinoro et al. 2021, Conflict of Interest], among them makers of such programs. The program tested by Peters et al. comes from a company, and the authors declare no relationship with such companies [Peters et al. 2026, Conflict of interest]. An interest does not make a result wrong. It is a reason to wait for an independent test. The first author of the FAVOR pilot of §5 is named as a co-founder of Pulse Medical [Yang et al. 2026 (FLAVOUR II by lesion characteristics), Disclosures] in the disclosures of a paper of 2026. They do not say since when, so it is open whether this already held for the pilot of 2016. He is also among the authors of FAVOR III China [Xu et al. 2021 (FAVOR III China, abstract), ¶4] and FLAVOUR II [Hu et al. 2025 (FLAVOUR II, abstract), ¶4]. One author of the study of Alamir et al. in §6 was employed by Medis [Alamir et al. 2024, Conflict of interest].
- **Medical recommendations.** We do not hold the guidelines themselves. The paper of PRECISE, published in 2023, reports that the American guideline recommends the ratio from CT for narrowings of 40 to 90% with class 2a [Douglas et al. 2023 (PRECISE), Introduction], a recommendation of moderate strength. Where the lecture gives a medical limit, it comes from a clinical review or a trial.
- **What the table of trials leaves out.** The trials differ in patients, drugs, and definitions of an infarction. The table is no ranking.

**To remember.** Take from this lecture the way of asking and not the numbers. An accuracy and a trial result belong to one program, one version, and one kind of patient.

Table of evidence

| Result                                                       | Source                                           | Kind of evidence                                                         | Cases and check                                                                |
|:-------------------------------------------------------------|:-------------------------------------------------|:-------------------------------------------------------------------------|:-------------------------------------------------------------------------------|
| Resistance of the small vessels                              | Gallinoro et al. 2021                            | measured in the artery, one hospital, looking back                       | 108 patients without a narrowing above 50%                                     |
| Resistance for each gram of muscle                           | Du et al. 2026                                   | wire and nuclear scan, looking back                                      | 654 patients                                                                   |
| Learned ratio against solver and wire                        | Itu et al. 2016, abstract                        | test by the maker, in patients with the wire                             | 87 patients, 125 narrowings, trained on artificial vessels                     |
| Registry MACHINE                                             | Coenen et al. 2018, abstract                     | five centres, compared with the wire, four authors from the maker        | 351 patients, 525 vessels                                                      |
| Effect of calcium                                            | Tesche et al. 2020, abstract                     | analysis of the same registry                                            | 314 patients, 482 vessels                                                      |
| Joint evaluation                                             | Lian and Zhang 2025                              | meta-analysis of 13 studies, large differences between them              | 10 of 13 studies retrospective                                                 |
| Two learned programs                                         | Li et al. 2024                                   | one hospital, without the wire                                           | 72 patients, 216 vessels                                                       |
| Network without a flow model                                 | Peters et al.                                    | retrospective, two hospitals, compared with the wire                     | 275 patients, 322 vessels, whether any took part in the training is not stated |
| TARGET                                                       | Yang et al. 2023, abstract, and design of 2020   | randomised trial of a strategy, learned ratio                            | 1,216 patients                                                                 |
| FORECAST                                                     | Curzen et al. 2021                               | randomised trial of a strategy, computed ratio                           | 1,400 patients                                                                 |
| PRECISE                                                      | Douglas et al. 2023                              | randomised trial of a strategy with several parts                        | 2,103 patients                                                                 |
| CRESCENT                                                     | Nous et al.                                      | calculation afterwards, no comparison with the wire                      | 53 patients, 42 with a ratio                                                   |
| Ratio from angiograms                                        | five trials of §4                                | randomised, three abstracts, two news pages                              | 1,839 to 3,825 patients                                                        |
| Assumed against measured flow                                | Tu et al. 2016 (FAVOR pilot), abstract           | planned in advance, 8 centres, compared with the wire, X-ray images      | 84 vessels, 73 patients                                                        |
| Physics-informed operator                                    | Xie et al. 2025, abstract, numbers from a review | authors’ own test against the wire                                       | 215 vessels, 184 persons                                                       |
| Network with flow equations and measurements                 | Zhang et al. 2024                                | authors’ own test, division of the patients not stated                   | 180 patients                                                                   |
| Network prepared with flow equations, for later heart events | Sun et al. 2025, preprint                        | authors’ own test, does not test the ratio                               | 634 narrowed arteries                                                          |
| Learned wall shear stress                                    | Alamir et al. 2024                               | authors’ own test, compared with simulations, patients divided           | 50 patients, 10 in each test                                                   |
| Learned wall shear stress with physical conditions           | Luo et al. 2026                                  | authors’ own test, compared with simulations, artificial vessels divided | 1,000 artificial vessels made from 40 people                                   |
| Resistance, diameter, flow                                   | ours                                             | calculation                                                              | made-up vessel                                                                 |

**To remember.** Read the third column first. A trial of a strategy, a comparison with the wire, and a comparison with a simulation support different sentences.

## Further reading

- Zhu et al. (2026): a review of the ratio from images, with solvers, networks, and mixed methods. The part on the conditions at the ends of the vessels belongs to §1 and §5 (Zhu et al. 2026a).
- Douglas et al. (2023): PRECISE, a clear example of a trial in which one component of the end point decides (Douglas et al. 2023 (PRECISE)).
- Curzen et al. (2021): FORECAST, a trial with a neutral result that explains why (Curzen et al. 2021 (FORECAST)).
- Sparasci et al. (2026): a clinical review of pressure measurements in the coronary arteries, with a part on patients whose large arteries are not narrowed (Sparasci et al. 2026).
- Bednarek et al. (2025): a review of learned ratios from CT and from angiograms, program by program (Bednarek et al. 2025).
- Gallinoro et al. (2021): how flow and resistance are measured in a coronary artery (Gallinoro et al. 2021).
- cm10 in the series on computational cardiovascular modelling: the same narrowing with a solver, from the image to the ratio.
- Background module M8 §2, §3, and §4 for agreement, sensitivity and specificity, and the area under the curve.

## References

- Alamir et al. 2024. Rapid prediction of wall shear stress in stenosed coronary arteries based on deep learning. https://www.frontiersin.org/journals/bioengineering-and-biotechnology/articles/10.3389/fbioe.2024.1360330/full
- American College of Cardiology 2026 (ALL-RISE news page). ALL-RISE: AI-Supported Coronary Flow Assessment Performs Similarly to Gold-Standard Wire-Based Testing. https://www.acc.org/Latest-in-Cardiology/Articles/2026/03/25/21/27/sun-830am-allrise-acc-2026
- American College of Cardiology 2026 (PIONEER IV news page). PIONEER IV: Angiography-Derived FFR vs. Usual Care in Patients Undergoing PCI. https://www.acc.org/Latest-in-Cardiology/Articles/2026/11/02/22/45/tues-145pm-pioneer-tct-2026
- Andersen et al. 2023 (FAVOR III Europe Japan design). Quantitative flow ratio versus fractional flow reserve for guiding percutaneous coronary intervention: design and rationale of the randomised FAVOR III Europe Japan trial. https://pmc.ncbi.nlm.nih.gov/articles/PMC10068862/
- Andersen et al. 2024 (FAVOR III Europe, abstract). Quantitative flow ratio versus fractional flow reserve for coronary revascularisation guidance (FAVOR III Europe): a multicentre, randomised, non-inferiority trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/39488224?resultType=core&format=json
- Andersen et al. 2026 (FAVOR III Europe at 2 years, abstract). Quantitative flow ratio versus fractional flow reserve: 2-year follow-up of the FAVOR III Europe trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/42077029?resultType=core&format=json
- Bednarek et al. 2025. Artificial Intelligence based fractional flow reserve. https://journals.viamedica.pl/cardiology_journal/article/view/102635/86239
- Coenen et al. 2018 (abstract). Diagnostic Accuracy of a Machine-Learning Approach to Coronary Computed Tomographic Angiography-Based Fractional Flow Reserve: Result From the MACHINE Consortium. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/29914866?resultType=core&format=json
- Curzen et al. 2021 (FORECAST). Fractional flow reserve derived from computed tomography coronary angiography in the assessment and management of stable chest pain: the FORECAST randomized trial. https://pmc.ncbi.nlm.nih.gov/articles/PMC8648068/
- Douglas et al. 2023 (PRECISE). Comparison of an Initial Risk-Based Testing Strategy vs Usual Testing in Stable Symptomatic Patients With Suspected Coronary Artery Disease. https://pmc.ncbi.nlm.nih.gov/articles/PMC10448364/
- Du et al. 2026. AutoNumerics: An Autonomous, PDE-Agnostic Multi-Agent Pipeline for Scientific Computing. https://arxiv.org/abs/2602.17607
- Eberhard et al. 2020. Machine learning-based CT fractional flow reserve assessment in acute chest pain: first experience. https://pmc.ncbi.nlm.nih.gov/articles/PMC7487397/
- FDA De Novo DEN130045 (FFRCT v1.4). DE NOVO CLASSIFICATION REQUEST FOR FFRCT V. 1.4. https://www.accessdata.fda.gov/cdrh_docs/reviews/den130045.Pdf
- Gallinoro et al. 2021. Microvascular Dysfunction in Patients With Type II Diabetes Mellitus: Invasive Assessment of Absolute Coronary Blood Flow and Microvascular Resistance Reserve. https://pmc.ncbi.nlm.nih.gov/articles/PMC8562107/
- Hu et al. 2025 (FLAVOUR II, abstract). Angiography-derived fractional flow reserve versus intravascular ultrasound to guide percutaneous coronary intervention in patients with coronary artery disease (FLAVOUR II): a multicentre, randomised, non-inferiority trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/40174597?resultType=core&format=json
- Itu et al. 2016 (abstract). A machine-learning approach for computation of fractional flow reserve from coronary computed tomography. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/27079692?resultType=core&format=json
- Li et al. 2024. CT coronary fractional flow reserve based on artificial intelligence using different software: a repeatability study. https://pmc.ncbi.nlm.nih.gov/articles/PMC11515450/
- Lian and Zhang 2025. The diagnostic performance of machine learning-based FFRCT for coronary artery disease: A meta-analysis. https://pmc.ncbi.nlm.nih.gov/articles/PMC12596863/
- Luo et al. 2026. Physics-informed graph neural networks for real-time prediction of wall shear stress in stenotic coronary arteries. https://www.nature.com/articles/s41598-026-47410-z.pdf
- Nous et al. 2020 (CRESCENT). Impact of machine-learning CT-derived fractional flow reserve for the diagnosis and management of coronary artery disease in the randomized CRESCENT trials. https://pmc.ncbi.nlm.nih.gov/articles/PMC8862271/
- Peters et al. 2026. Diagnostic performance of a coronary CT angiography-based deep learning model for the prediction of vessel-specific ischemia. https://link.springer.com/content/pdf/10.1007/s00330-025-12048-4.pdf
- Redfors et al. 2025 (ALL-RISE design). FFRangio-guided versus pressure wire-guided PCI: design and rationale of the multicentre, randomised ALL-RISE trial. https://pmc.ncbi.nlm.nih.gov/articles/PMC12346859/
- Serruys et al. 2026 (PIONEER IV). Angiography-derived fractional flow reserve- vs usual care-guided percutaneous coronary intervention: interim analysis of the PIONEER IV trial. https://pmc.ncbi.nlm.nih.gov/articles/PMC13634640/
- Sparasci et al. 2026. Invasive Coronary Physiology in Contemporary Practice: From Lesion Selection to Comprehensive PCI Guidance and Functional Phenotyping. https://pmc.ncbi.nlm.nih.gov/articles/PMC13360906/
- Sun et al. 2025. Physics-informed self-supervised learning for predictive modeling of coronary artery digital twins. https://arxiv.org/abs/2512.03055
- Tesche et al. 2020 (abstract). Influence of Coronary Calcium on Diagnostic Performance of Machine Learning CT-FFR: Results From MACHINE Registry. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/31422141?resultType=core&format=json
- Tu et al. 2016 (FAVOR pilot, abstract). Diagnostic Accuracy of Fast Computational Approaches to Derive Fractional Flow Reserve From Diagnostic Coronary Angiography: The International Multicenter FAVOR Pilot Study. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/27712739?resultType=core&format=json
- Xie et al. 2025 (abstract). Bi-variational physics-informed operator network for fractional flow reserve curve assessment from coronary angiography. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/40245779?resultType=core&format=json
- Xu et al. 2021 (FAVOR III China, abstract). Angiographic quantitative flow ratio-guided coronary intervention (FAVOR III China): a multicentre, randomised, sham-controlled trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/34742368?resultType=core&format=json
- Yang et al. 2020 (TARGET design). The effect of on-site CT-derived fractional flow reserve on the management of decision making for patients with stable chest pain (TARGET trial): objective, rationale, and design. https://pmc.ncbi.nlm.nih.gov/articles/PMC7439553/
- Yang et al. 2023 (TARGET, abstract). On-Site Computed Tomography-Derived Fractional Flow Reserve to Guide Management of Patients With Stable Coronary Artery Disease: The TARGET Randomized Trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/36870065?resultType=core&format=json
- Yang et al. 2026 (FLAVOUR II by lesion characteristics). Angiography-Derived FFR Versus IVUS to Guide PCI According to Angiographic Lesion Characteristics. https://pmc.ncbi.nlm.nih.gov/articles/PMC13574350/
- Zhang et al. 2024 (MICCAI). Variational Field Constraint Learning for Degree of Coronary Artery Ischemia Assessment. https://papers.miccai.org/miccai-2024/paper/0134_paper.pdf
- Zhu et al. 2026a. Imaging-Derived Coronary Fractional Flow Reserve: Advances in Physics-Based, Machine Learning, and Physics-Informed Methods. https://arxiv.org/abs/2602.16000
